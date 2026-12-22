"""Unit tests for container lifecycle argv construction.

These hand ``_start_stack`` a stated config, stub out the runtime checks and
the actual subprocess invocation, then assert on the argv that ``_start_stack`` would run —
the cheapest way to lock in flag behavior (notably ``--build`` under ``--dev``)
without a container runtime.
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from osprey.agent_record.config import HISTORY_SERVICE
from osprey.bluesky_bridge_connection import LANE_KEYS
from osprey.deployment import compose_generator, container_lifecycle
from osprey.deployment.errors import (
    ArchiverClientMissingError,
    DeploymentPreconditionError,
    UnmetPreconditionsError,
)
from osprey.deployment.web_terminals import postup_hooks, provision, render_images
from tests._archive_job import deploy_archive_jobs_in_process
from tests._scoped_stdlib import scoped
from tests.deployment._dotenv import project_env
from tests.deployment._fake_run import completed


@pytest.fixture(autouse=True)
def _inert_orphan_reconcile(monkeypatch):
    """Keep the off-roster container sweep out of every argv test by default.

    ``_start_stack`` reconciles the roster before the host-port preflight, and
    that sweep asks the runtime for a container listing -- through the real
    runtime detection, which the runtime-less macOS unit cell answers with
    ``RuntimeError``. The sweep is a collaborator with its own tests
    (tests/deployment/web_terminals/test_lifecycle.py); the tests here are
    about the compose argv around it, and the two that are about the sweep's
    place in the sequence install their own recording stand-in on top.
    """
    monkeypatch.setattr(container_lifecycle, "remove_orphan_terminals", lambda config: {})


def _web_terminals_on() -> dict:
    """An enabled web-terminals stanza with no users, on its default tier."""
    return {
        "enabled": True,
        "default_tier": "assistant",
        "renders": {"assistant": {"kind": "tier", "project": "demo-assistant"}},
    }


def _fake_popen(record):
    """A ``subprocess.Popen`` stand-in for the watched capture path.

    The dev-mode ``compose build`` runs with an ``on_line`` watcher, which
    routes it through ``Popen`` rather than ``subprocess.run`` — so a test that
    fakes only ``run`` would let the build escape to a real child. The stand-in
    records the argv through ``record(cmd, env)``, yields no output, and exits
    0, keeping the argv assertions blind to which of the two paths ran a call.
    """

    class FakePopen:
        def __init__(self, cmd, env=None, **kwargs):
            record(list(cmd), env)
            self.stdout = iter(())

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def wait(self):
            return 0

    return FakePopen


@pytest.fixture
def captured_argv(stubbed_start, monkeypatch, tmp_path):
    """Patch _start_stack's collaborators and capture the compose argv.

    Runs in ``detached=True`` mode so the call lands on ``subprocess.run`` (which
    we capture) rather than ``os.execvpe`` (which would replace the process).
    """
    captured: dict = {}

    monkeypatch.chdir(tmp_path)
    stubbed_start.config = {"deployed_services": ["event_dispatcher"]}
    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config: ["docker", "compose"]
    )
    # Every deployment builds the project image, which agent-record runs on
    # and every render image is built FROM; that build has its own tests, and
    # these are about the compose argv.
    monkeypatch.setattr(container_lifecycle, "_build_project_image", lambda *a, **k: None)
    monkeypatch.setattr(
        container_lifecycle, "build_deployment_image", lambda *a, **k: "deployment:local"
    )

    def _fake_run(cmd, env=None, check=False, **kwargs):  # noqa: ARG001 - subprocess.run's keywords
        captured["cmd"] = cmd
        captured["env"] = env
        return completed(returncode=0)

    scoped(monkeypatch, container_lifecycle, "subprocess", run=_fake_run)
    scoped(monkeypatch, "osprey.deployment.subprocess_capture", "subprocess", run=_fake_run)
    scoped(
        monkeypatch,
        "osprey.deployment.subprocess_capture",
        "subprocess",
        Popen=_fake_popen(lambda cmd, env: captured.update(cmd=cmd, env=env)),
    )
    return captured


def _addresses(cmd: list[str], compose_filename: str) -> bool:
    """True when this argv's ``-f`` list names *compose_filename*.

    The pinned invocation contract spells every ``-f`` as a repo-anchored
    absolute path, so a plain ``filename in cmd`` membership does not hold.
    Matched on the trailing path segment, which keeps ``docker-compose.yml``
    from matching ``docker-compose.web.yml``.
    """
    return any(arg == compose_filename or arg.endswith("/" + compose_filename) for arg in cmd)


def _reconcile_ups(calls: list[dict]) -> list[dict]:
    """The stack-wide ``up`` reconciles among *calls*.

    Excludes the deploy's service-scoped ``up -d --force-recreate nginx``
    (see provision.py's nginx rebind): that invocation is compose's spelling
    of "recreate this one container", not a stack reconcile, and the tests
    counting reconciles must not start double-counting because of it.
    """
    return [c for c in calls if "up" in c["cmd"] and "--force-recreate" not in c["cmd"]]


def test_start_dev_mode_ups_no_build(stubbed_start, captured_argv):
    """--dev builds in a separate step, so the final `up` carries --no-build,
    never --build in the same invocation (see the Defect A split tests for the
    full build-then-up assertion)."""
    stubbed_start.start(detached=True, dev_mode=True)
    assert "up" in captured_argv["cmd"]
    assert "--no-build" in captured_argv["cmd"]
    assert "--build" not in captured_argv["cmd"]


def test_start_non_dev_omits_build(stubbed_start, captured_argv):
    """Non-dev leaves a plain `up` (neither --build nor --no-build) so compose's
    implicit build-on-up still covers a build-only service with no upstream tag."""
    stubbed_start.start(detached=True, dev_mode=False)
    assert "--build" not in captured_argv["cmd"]
    assert "--no-build" not in captured_argv["cmd"]
    assert "up" in captured_argv["cmd"]


# ---------------------------------------------------------------------------
# Dispatch token auto-generation (fail-closed auth)
# ---------------------------------------------------------------------------


@pytest.fixture
def _clean_token_env(monkeypatch):
    """Ensure the dispatch token vars are unset in the process env."""
    monkeypatch.delenv("EVENT_DISPATCHER_TOKEN", raising=False)
    monkeypatch.delenv("DISPATCH_WORKER_TOKEN", raising=False)


@pytest.mark.usefixtures("captured_argv")
def test_start_generates_tokens_when_unset(stubbed_start, _clean_token_env, tmp_path):
    stubbed_start.start(detached=True, dev_mode=False)

    env = project_env(tmp_path)
    assert env.get("EVENT_DISPATCHER_TOKEN") and env["EVENT_DISPATCHER_TOKEN"] != "dev-token"
    assert env.get("DISPATCH_WORKER_TOKEN") and env["DISPATCH_WORKER_TOKEN"] != "dev-token"
    # token_urlsafe(32) → ~43 url-safe chars
    assert len(env["EVENT_DISPATCHER_TOKEN"]) >= 40


@pytest.mark.usefixtures("captured_argv")
def test_token_generation_is_idempotent(stubbed_start, _clean_token_env, tmp_path):
    stubbed_start.start(detached=True)
    first = project_env(tmp_path)
    stubbed_start.start(detached=True)
    second = project_env(tmp_path)

    assert first["EVENT_DISPATCHER_TOKEN"] == second["EVENT_DISPATCHER_TOKEN"]
    assert first["DISPATCH_WORKER_TOKEN"] == second["DISPATCH_WORKER_TOKEN"]
    # No duplicate keys appended on the second run.
    text = (tmp_path / ".env").read_text()
    assert text.count("EVENT_DISPATCHER_TOKEN=") == 1
    assert text.count("DISPATCH_WORKER_TOKEN=") == 1


@pytest.mark.usefixtures("captured_argv")
def test_existing_env_token_is_preserved(stubbed_start, _clean_token_env, tmp_path):
    (tmp_path / ".env").write_text("EVENT_DISPATCHER_TOKEN=my-real-token\n", encoding="utf-8")

    stubbed_start.start(detached=True)

    env = project_env(tmp_path)
    assert env["EVENT_DISPATCHER_TOKEN"] == "my-real-token"  # untouched
    assert env.get("DISPATCH_WORKER_TOKEN")  # the missing one was generated


@pytest.mark.usefixtures("captured_argv")
def test_process_env_token_not_written_to_dotenv(stubbed_start, monkeypatch, tmp_path):
    monkeypatch.setenv("EVENT_DISPATCHER_TOKEN", "from-shell")
    monkeypatch.delenv("DISPATCH_WORKER_TOKEN", raising=False)

    stubbed_start.start(detached=True)

    env = project_env(tmp_path)
    # A token resolvable from the process env is not duplicated into .env.
    assert "EVENT_DISPATCHER_TOKEN" not in env
    assert env.get("DISPATCH_WORKER_TOKEN")


def test_non_dispatch_deploy_generates_no_tokens(
    stubbed_start, monkeypatch, _clean_token_env, tmp_path
):
    monkeypatch.chdir(tmp_path)
    stubbed_start.config = {"deployed_services": ["mock"]}
    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    # Every deployment builds the project image, which agent-record runs on;
    # that build has its own tests, and this one is about the compose argv.
    monkeypatch.setattr(container_lifecycle, "_build_project_image", lambda *a, **k: None)
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config: ["docker", "compose"]
    )
    scoped(monkeypatch, container_lifecycle, "subprocess", run=lambda *a, **k: completed())
    scoped(
        monkeypatch,
        "osprey.deployment.subprocess_capture",
        "subprocess",
        run=lambda *a, **k: completed(),
    )

    stubbed_start.start(detached=True)

    assert not (tmp_path / ".env").exists()


@pytest.mark.usefixtures("captured_argv")
def test_an_exposed_deploy_refuses_an_empty_token(stubbed_start, monkeypatch):
    # A token explicitly set empty must not be auto-overwritten, and a deployment
    # reachable off-host must refuse rather than bind a fail-open server to it.
    monkeypatch.setenv("EVENT_DISPATCHER_TOKEN", "")
    monkeypatch.delenv("DISPATCH_WORKER_TOKEN", raising=False)

    with pytest.raises(RuntimeError, match="reachable off-host with an empty token"):
        stubbed_start.start(detached=True, expose_network=True)


# ---------------------------------------------------------------------------
# Web-terminal reconcile (osprey up, modules.web_terminals.enabled)
# ---------------------------------------------------------------------------


@pytest.fixture
def captured_web_runs(stubbed_start, monkeypatch, tmp_path):
    """Patch _start_stack's collaborators for a web-terminals-enabled deploy.

    Captures every ``subprocess.run`` invocation (argv + env) in order, so
    tests can inspect both the ``pull`` and the ``up -d`` calls the web
    reconcile path issues. ``write_web_terminal_artifacts`` is stubbed out —
    its own rendering is covered by ``tests/deployment/web_terminals/``, not
    here — but still records that it was called with the config.

    The post-up host-reachability probe answers ``True``, i.e. this deploy's
    landing page is reachable — the ordinary outcome, and the only one these
    tests are about. Left real it would open a socket to the deployment's real
    gateway port five times over ten seconds and then, finding nothing, ask
    Docker Desktop about host networking and bounce the stack, putting three
    host-inspection commands into ``calls`` that no test here is asserting
    about. Its unreachable and self-heal branches are covered directly in
    ``tests/deployment/web_terminals/test_postup_hooks.py``.

    Defaults to registry mode (no ``image_source`` key), so a
    ``.env.users`` marker is pre-written to ``tmp_path``:
    ``ensure_env_production``'s registry-mode branch only exists-checks (see
    its own tests), so without this every test using this fixture would hit
    its "not found" RuntimeError before ever reaching a compose call.
    """
    calls: list[dict] = []
    written: list = []

    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env.users").write_text("", encoding="utf-8")
    stubbed_start.config = {
        "deployed_services": [],
        "modules": {"web_terminals": _web_terminals_on()},
    }
    stubbed_start.files = []
    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    monkeypatch.setattr(provision, "get_runtime_command", lambda config: ["docker", "compose"])
    monkeypatch.setattr(postup_hooks, "get_runtime_command", lambda config: ["docker", "compose"])
    monkeypatch.setattr(postup_hooks, "_host_port_answers", lambda url, attempts, delay: True)
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config: ["docker", "compose"]
    )

    def _fake_write_artifacts(config, _dest_dir="."):
        written.append(config)
        return []

    monkeypatch.setattr(provision, "write_web_terminal_artifacts", _fake_write_artifacts)
    # Every deployment builds the project image, which agent-record runs on
    # and every render image is built FROM; that build has its own tests, and
    # these are about the compose argv.
    monkeypatch.setattr(container_lifecycle, "_build_project_image", lambda *a, **k: None)
    monkeypatch.setattr(
        container_lifecycle, "build_deployment_image", lambda *a, **k: "deployment:local"
    )

    def _fake_run(cmd, env=None, check=False, **kwargs):  # noqa: ARG001 - subprocess.run's keywords
        calls.append({"cmd": list(cmd), "env": env})
        return completed(returncode=0)

    scoped(monkeypatch, container_lifecycle, "subprocess", run=_fake_run)
    scoped(monkeypatch, "osprey.deployment.subprocess_capture", "subprocess", run=_fake_run)
    return {"calls": calls, "written": written}


def test_web_only_deploy_does_not_early_return(stubbed_start, captured_web_runs):
    """Empty deployed_services + web_terminals.enabled must still reconcile."""
    stubbed_start.start(detached=False)

    assert captured_web_runs["written"], "write_web_terminal_artifacts was never called"
    assert captured_web_runs["calls"], "no compose commands were run"


def test_web_deploy_writes_artifacts_and_includes_web_compose_file(
    stubbed_start, captured_web_runs
):
    stubbed_start.start(detached=False)

    up_calls = _reconcile_ups(captured_web_runs["calls"])
    assert len(up_calls) == 1
    up_cmd = up_calls[0]["cmd"]
    assert "-f" in up_cmd
    assert _addresses(up_cmd, "docker-compose.web.yml")


def test_web_deploy_always_runs_detached(stubbed_start, captured_web_runs):
    """Even with detached=False, the web path never execvpe's — it always
    lands on subprocess.run with -d, since compose up (non-detached) would
    replace the process and the post-up hook could never run."""
    stubbed_start.start(detached=False)

    up_calls = _reconcile_ups(captured_web_runs["calls"])
    assert len(up_calls) == 1
    assert "-d" in up_calls[0]["cmd"]


def test_web_deploy_pins_compose_project_name(stubbed_start, captured_web_runs):
    stubbed_start.start(detached=False)

    for call in captured_web_runs["calls"]:
        assert call["env"] is not None
        assert "COMPOSE_PROJECT_NAME" in call["env"]


def test_web_deploy_force_recreate_stays_scoped_to_nginx(stubbed_start, captured_web_runs):
    """An idempotent re-deploy must never bounce live terminals: the ONLY
    force-recreate a deploy may issue is the service-scoped nginx rebind
    (its file bind mounts point at the previous build's inodes — see
    provision.py). A bare `up -d --force-recreate` restarting every user's
    container is exactly what this pins against."""
    stubbed_start.start(detached=False)

    cmds = [c["cmd"] for c in captured_web_runs["calls"]]
    assert any("pull" in cmd for cmd in cmds)
    assert any("up" in cmd and "-d" in cmd for cmd in cmds)
    for cmd in cmds:
        if "--force-recreate" in cmd:
            assert cmd[-4:] == ["up", "-d", "--force-recreate", "nginx"], cmd


def test_web_deploy_no_wildcard_or_prune_flags(stubbed_start, captured_web_runs):
    stubbed_start.start(detached=False)

    for call in captured_web_runs["calls"]:
        cmd = call["cmd"]
        assert "prune" not in cmd
        assert "-a" not in cmd
        assert not any(arg == "--all" for arg in cmd)


def test_services_only_deploy_is_unchanged(stubbed_start, captured_argv):
    """No web_terminals.enabled -> the pre-existing services path is untouched:
    still a single subprocess.run/up invocation, no -f docker-compose.web.yml,
    no pull step."""
    stubbed_start.start(detached=True)

    assert not _addresses(captured_argv["cmd"], "docker-compose.web.yml")
    assert "pull" not in captured_argv["cmd"]
    assert "up" in captured_argv["cmd"]


# ---------------------------------------------------------------------------
# _web_terminals_enabled — null-stanza defense (review fix #1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"modules": {}},
        {"modules": None},
        {"modules": {"web_terminals": None}},
        {"modules": {"web_terminals": {"enabled": False}}},
    ],
)
def test_web_terminals_enabled_treats_null_stanza_as_disabled(config):
    """A present-but-null `modules` or `modules.web_terminals` stanza (e.g. a
    bare `web_terminals:` key in YAML, which parses to None) must read as
    disabled, not raise — matching lint's own _as_dict coercion."""
    assert container_lifecycle._web_terminals_enabled(config) is False


def test_web_terminals_enabled_true_when_set():
    config = {"modules": {"web_terminals": {"enabled": True}}}
    assert container_lifecycle._web_terminals_enabled(config) is True


def test_start_does_not_crash_on_null_web_terminals_stanza(stubbed_start, monkeypatch, tmp_path):
    """A null modules.web_terminals stanza + empty deployed_services is no
    empty stack: agent-record is always started, so the start goes on to the
    runtime check rather than returning early, and the null stanza does not
    crash it on the way."""

    class _ReachedTheRuntimeCheck(Exception):
        pass

    def _runtime_check(_config):
        raise _ReachedTheRuntimeCheck

    monkeypatch.chdir(tmp_path)
    stubbed_start.config = {"deployed_services": [], "modules": {"web_terminals": None}}
    stubbed_start.files = []
    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", _runtime_check)

    with pytest.raises(_ReachedTheRuntimeCheck):
        stubbed_start.start(detached=True)


# ---------------------------------------------------------------------------
# Web reconcile dev_mode --build (review fix #2)
#
# --build only ever belongs on the BACKEND SERVICES invocation (it rebuilds a
# stale cached image tag like osprey-dispatch:local); the web stack's images
# (nginx:*-alpine, <registry>/web-terminal:latest) have no `build:` block, so
# it never gets --build regardless of dev_mode. A web-terminals-ONLY deploy
# (no services invocation at all) therefore never emits --build anywhere.
# ---------------------------------------------------------------------------


def test_web_only_deploy_dev_mode_never_adds_build(stubbed_start, captured_web_runs):
    """No backend services -> no services invocation -> nowhere for --build to
    land, even under --dev."""
    stubbed_start.start(detached=False, dev_mode=True)

    up_calls = _reconcile_ups(captured_web_runs["calls"])
    assert len(up_calls) == 1
    assert "--build" not in up_calls[0]["cmd"]
    assert "-d" in up_calls[0]["cmd"]


def test_web_only_deploy_non_dev_mode_omits_build(stubbed_start, captured_web_runs):
    stubbed_start.start(detached=False, dev_mode=False)

    up_calls = _reconcile_ups(captured_web_runs["calls"])
    assert len(up_calls) == 1
    assert "--build" not in up_calls[0]["cmd"]


# ---------------------------------------------------------------------------
# Combined services + web_terminals deploy (review fix #3)
# ---------------------------------------------------------------------------


@pytest.fixture
def captured_combined_runs(stubbed_start, monkeypatch, tmp_path):
    """Both a backend service (event_dispatcher) and web_terminals enabled.

    Tracks subprocess.run calls plus how many times _build_project_image and
    _ensure_service_tokens fire, to prove the combined deploy does one
    detached reconcile rather than double-running the shared prelude.
    """
    calls: list[dict] = []
    build_calls: list[dict] = []
    token_calls: list[dict] = []

    monkeypatch.chdir(tmp_path)
    # Registry mode (default) -- pre-write .env.users so
    # ensure_env_production's exists-check passes (see captured_web_runs).
    (tmp_path / ".env.users").write_text("", encoding="utf-8")
    stubbed_start.config = {
        "deployed_services": ["event_dispatcher"],
        "modules": {"web_terminals": _web_terminals_on()},
    }
    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    monkeypatch.setattr(provision, "get_runtime_command", lambda config: ["docker", "compose"])
    monkeypatch.setattr(postup_hooks, "get_runtime_command", lambda config: ["docker", "compose"])
    monkeypatch.setattr(postup_hooks, "_host_port_answers", lambda url, attempts, delay: True)
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config: ["docker", "compose"]
    )
    monkeypatch.setattr(provision, "write_web_terminal_artifacts", lambda config, dest_dir=".": [])

    def _fake_build(config, dev_mode, _env, _build_context=None, compose_files=None):
        build_calls.append({"config": config, "dev_mode": dev_mode, "compose_files": compose_files})

    monkeypatch.setattr(container_lifecycle, "_build_project_image", _fake_build)

    def _fake_tokens(config, _expose_network, _env_path=None):
        token_calls.append({"config": config})

    monkeypatch.setattr(container_lifecycle, "_ensure_service_tokens", _fake_tokens)

    def _fake_run(cmd, env=None, check=False, **kwargs):  # noqa: ARG001 - subprocess.run's keywords
        calls.append({"cmd": list(cmd), "env": env})
        return completed(returncode=0)

    scoped(monkeypatch, container_lifecycle, "subprocess", run=_fake_run)
    scoped(monkeypatch, "osprey.deployment.subprocess_capture", "subprocess", run=_fake_run)
    scoped(
        monkeypatch,
        "osprey.deployment.subprocess_capture",
        "subprocess",
        Popen=_fake_popen(lambda cmd, env: calls.append({"cmd": cmd, "env": env})),
    )
    return {"calls": calls, "build_calls": build_calls, "token_calls": token_calls}


def test_combined_services_and_web_deploy_two_detached_up_calls(
    stubbed_start, captured_combined_runs
):
    """Real-daemon regression guard (compose path-resolution bug):

    Compose resolves every relative path in EVERY merged `-f` file against
    the directory of the FIRST `-f` file. compose_files (build/services/...)
    and docker-compose.web.yml (project root) are written to resolve against
    two DIFFERENT directories, so they must never be merged into one `-f ...
    -f docker-compose.web.yml` argv -- a real `osprey up` with both
    enabled failed immediately with "env file .../build/services/
    .env.users not found" until this was split into two invocations.
    """
    stubbed_start.start(detached=False)

    up_calls = _reconcile_ups(captured_combined_runs["calls"])
    assert len(up_calls) == 2

    services_up = [c["cmd"] for c in up_calls if _addresses(c["cmd"], "docker-compose.yml")]
    web_up = [c["cmd"] for c in up_calls if _addresses(c["cmd"], "docker-compose.web.yml")]
    assert len(services_up) == 1
    assert len(web_up) == 1

    # The services and web compose files must never appear together in one
    # argv -- that merge is exactly what broke path resolution.
    assert not _addresses(services_up[0], "docker-compose.web.yml")
    assert not _addresses(web_up[0], "docker-compose.yml")

    for cmd in (services_up[0], web_up[0]):
        assert "-d" in cmd


def test_combined_services_up_gets_dev_build_web_up_never_does(
    stubbed_start, captured_combined_runs
):
    """Under --dev the services stack builds in its OWN step then `up --no-build`
    (never `up --build` in one call, per Defect A); the web stack never builds."""
    stubbed_start.start(detached=False, dev_mode=True)

    cmds = [c["cmd"] for c in captured_combined_runs["calls"]]
    up_calls = [c for c in cmds if "up" in c]
    services_up = next(c for c in up_calls if _addresses(c, "docker-compose.yml"))
    web_up = next(c for c in up_calls if _addresses(c, "docker-compose.web.yml"))

    # A standalone services `build` ran (services compose file, no `up`).
    services_build = [c for c in cmds if c[-1] == "build" and _addresses(c, "docker-compose.yml")]
    assert len(services_build) == 1

    # No `up --build` anywhere; the services `up` is explicitly --no-build.
    assert not any("up" in c and "--build" in c for c in cmds)
    assert "--no-build" in services_up
    assert "--build" not in web_up
    assert "--no-build" not in web_up


def test_combined_services_and_web_deploy_build_and_tokens_called_once(
    stubbed_start, captured_combined_runs
):
    stubbed_start.start(detached=False)

    assert len(captured_combined_runs["build_calls"]) == 1
    assert len(captured_combined_runs["token_calls"]) == 1


def test_web_only_deploy_never_runs_a_services_up(stubbed_start, captured_web_runs):
    """No deployed_services -> no services `up` invocation at all (compose
    `up` on the network-only top-level file with zero services fails
    outright with "no service selected")."""
    stubbed_start.start(detached=False)

    up_calls = [c["cmd"] for c in _reconcile_ups(captured_web_runs["calls"])]
    assert len(up_calls) == 1
    assert _addresses(up_calls[0], "docker-compose.web.yml")


def test_combined_deploy_services_up_never_pulls(stubbed_start, captured_combined_runs):
    """Only the web stack's images are always registry-hosted; a deployed
    service may declare only a `build:` block with no published upstream tag,
    and `compose pull` hard-fails on that -- so the services invocation must
    never carry a `pull` step (matching the plain non-web path, which never
    pulls either)."""
    stubbed_start.start(detached=False)

    pull_calls = [c["cmd"] for c in captured_combined_runs["calls"] if "pull" in c["cmd"]]
    assert len(pull_calls) == 1
    assert _addresses(pull_calls[0], "docker-compose.web.yml")
    assert not _addresses(pull_calls[0], "docker-compose.yml")


# ---------------------------------------------------------------------------
# enable_linger (task 2.3) -- rootless-podman persistence via loginctl
# ---------------------------------------------------------------------------


def test_web_deploy_docker_runtime_linger_adds_no_subprocess_calls(
    stubbed_start, captured_web_runs
):
    """captured_web_runs defaults to docker -- the post-up hook's linger step
    must add zero subprocess calls beyond the ordinary rm preflight + pull + up
    + nginx config reload."""
    stubbed_start.start(detached=False)

    assert len(captured_web_runs["calls"]) == 4


def test_web_deploy_callsenable_linger_in_post_up_hook(stubbed_start, monkeypatch, tmp_path):
    """The post-up hook wires enable_linger(config, run_env) -- the same
    COMPOSE_PROJECT_NAME-pinned env the compose calls around it use."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env.users").write_text("", encoding="utf-8")
    stubbed_start.config = {
        "deployed_services": [],
        "modules": {"web_terminals": _web_terminals_on()},
    }
    stubbed_start.files = []
    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    monkeypatch.setattr(provision, "get_runtime_command", lambda config: ["podman", "compose"])
    monkeypatch.setattr(postup_hooks, "get_runtime_command", lambda config: ["podman", "compose"])
    monkeypatch.setattr(postup_hooks, "_host_port_answers", lambda url, attempts, delay: True)
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config: ["podman", "compose"]
    )
    monkeypatch.setattr(provision, "write_web_terminal_artifacts", lambda config, dest_dir=".": [])
    # Every deployment builds the project image, which agent-record runs on;
    # that build has its own tests, and this one is about the compose argv.
    monkeypatch.setattr(container_lifecycle, "_build_project_image", lambda *a, **k: None)
    scoped(
        monkeypatch, container_lifecycle, "subprocess", run=lambda *a, **k: completed(returncode=0)
    )
    scoped(
        monkeypatch,
        "osprey.deployment.subprocess_capture",
        "subprocess",
        run=lambda *a, **k: completed(returncode=0),
    )

    linger_calls = []
    monkeypatch.setattr(
        provision,
        "enable_linger",
        lambda config, run_env: linger_calls.append(run_env),
    )

    stubbed_start.start(detached=False)

    assert len(linger_calls) == 1
    assert "COMPOSE_PROJECT_NAME" in linger_calls[0]


# ---------------------------------------------------------------------------
# deploy_up_web_terminals mode wiring (Task 3.3) -- image_source local vs.
# registry branching: ensure_env_production always runs first, build_render_images
# is wired via resolve_cards(strict=True) in local mode only, and local mode
# never emits a `pull` argv (the pull-guard: `compose pull` hard-fails on a
# local-only tag).
# ---------------------------------------------------------------------------


def _web_terminals_config(image_source: str, **web_terminals_overrides) -> dict:
    """A minimal web-terminals-only facility config for the given image_source.

    Always carries a render catalog + default_tier (satisfies local
    mode's own configuration requirement, matching build_render_images'
    ValueError guard) even for registry-mode tests, so the same helper
    covers both branches without a second config shape. The root opens every
    switch door, so it floors nothing a tier could lift and the unrendered
    ``ops`` tier is not a privilege question.
    """
    web_terminals = {
        "enabled": True,
        "image_source": image_source,
        "default_tier": "ops",
        "renders": {
            "ops": {
                "kind": "tier",
                "project": "ops-app",
                "project_path": "/nonexistent/ops-app",
                "build_profile": "tiers/ops.yml",
            }
        },
    }
    web_terminals.update(web_terminals_overrides)
    return {
        "deployed_services": [],
        "facility": {"prefix": "test"},
        "registry": {"url": "registry.example.org/test"},
        "web": {
            "terminal": True,
            "config_panel": {"enabled": True},
        },
        "modules": {"web_terminals": web_terminals},
    }


@pytest.fixture
def _mode_wiring_collab(monkeypatch, tmp_path):
    """Collaborator stubs shared by the mode-wiring tests: chdir,
    verify_runtime_is_running, get_runtime_command, write_web_terminal_artifacts,
    and a captured subprocess.run that returns a 0-exit CompletedProcess stand-in
    (needed because run_verify_script inspects .returncode on every call it
    makes, not just compose's). Deliberately does NOT pre-write .env.users
    or .env -- each test supplies exactly what its mode needs to exercise
    ensure_env_production's own branches.
    """
    calls: list[dict] = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    monkeypatch.setattr(provision, "get_runtime_command", lambda config: ["docker", "compose"])
    monkeypatch.setattr(postup_hooks, "get_runtime_command", lambda config: ["docker", "compose"])
    monkeypatch.setattr(render_images, "get_runtime_command", lambda config: ["docker", "compose"])
    monkeypatch.setattr(postup_hooks, "_host_port_answers", lambda url, attempts, delay: True)
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config: ["docker", "compose"]
    )
    monkeypatch.setattr(provision, "write_web_terminal_artifacts", lambda config, dest_dir=".": [])
    # Every deployment builds the project image, which agent-record runs on
    # and every render image is built FROM; that build has its own tests, and
    # these are about the compose argv.
    monkeypatch.setattr(container_lifecycle, "_build_project_image", lambda *a, **k: None)
    monkeypatch.setattr(
        container_lifecycle, "build_deployment_image", lambda *a, **k: "deployment:local"
    )
    # The host-port preflight ahead of the mode branch has its own tests and
    # would probe this roster's real index ports on the machine running the
    # suite. Inert here so the mode-wiring tests exercise only the
    # local/registry step ordering.
    monkeypatch.setattr(container_lifecycle, "_preflight_host_ports", lambda *a, **k: None)
    # The render-render check is a separate concern with its own dedicated
    # tests below; keep it inert here so the mode-wiring tests exercise only the
    # local/registry step ordering rather than any repo's rendered state.
    monkeypatch.setattr(
        provision,
        "verify_renders",
        lambda config, resolved_users, repo_root=None: None,
    )

    def _fake_run(cmd, **kwargs):
        calls.append({"cmd": list(cmd), "env": kwargs.get("env")})
        return completed(returncode=0)

    scoped(monkeypatch, container_lifecycle, "subprocess", run=_fake_run)
    scoped(monkeypatch, "osprey.deployment.subprocess_capture", "subprocess", run=_fake_run)
    return calls


def test_local_mode_never_emits_a_pull_argv(
    stubbed_start, monkeypatch, tmp_path, _mode_wiring_collab
):
    (tmp_path / ".env").write_text("FOO=bar\n", encoding="utf-8")
    config = _web_terminals_config("local")
    stubbed_start.config = config
    stubbed_start.files = []
    # The default tier is served with nobody on it, so local mode builds it;
    # the build is recorded rather than run.
    builds: list[list[str]] = []
    monkeypatch.setattr(render_images, "run_captured", lambda cmd, **k: builds.append(list(cmd)))

    stubbed_start.start(detached=False)

    cmds = [c["cmd"] for c in _mode_wiring_collab]
    assert not any("pull" in cmd for cmd in cmds + builds)
    assert [cmd[cmd.index("-t") + 1] for cmd in builds] == ["ops-app:local"]
    assert any("up" in cmd and "-d" in cmd for cmd in cmds)
    # ensure_env_production generated .env.users from .env since neither
    # was present -- local mode's own branch, exercised end-to-end here.
    assert (tmp_path / ".env.users").is_file()


def test_registry_mode_still_pulls(stubbed_start, tmp_path, _mode_wiring_collab):
    (tmp_path / ".env.users").write_text("", encoding="utf-8")
    config = _web_terminals_config("registry")
    stubbed_start.config = config
    stubbed_start.files = []

    stubbed_start.start(detached=False)

    cmds = [c["cmd"] for c in _mode_wiring_collab]
    assert any("pull" in cmd for cmd in cmds)
    assert any("up" in cmd and "-d" in cmd for cmd in cmds)


def test_up_force_recreates_nginx_after_web_stack_up(stubbed_start, tmp_path, _mode_wiring_collab):
    """`up -d` never restarts a running nginx whose bind-mounted files changed
    (the container definition is unchanged) — and because the build stage
    regenerates build/'s inodes, a running nginx's file bind mounts point at
    the previous render's inodes, which `nginx -s reload` cannot see past. The
    deploy must issue a service-scoped `up -d --force-recreate nginx` — after
    the web stack's own up, so the recreate rebinds against the final state."""
    (tmp_path / ".env.users").write_text("", encoding="utf-8")
    config = _web_terminals_config("registry")
    stubbed_start.config = config
    stubbed_start.files = []

    stubbed_start.start(detached=False)

    cmds = [c["cmd"] for c in _mode_wiring_collab]
    recreate_idx = next(
        (i for i, cmd in enumerate(cmds) if cmd[-4:] == ["up", "-d", "--force-recreate", "nginx"]),
        None,
    )
    assert recreate_idx is not None, f"no nginx force-recreate argv emitted: {cmds}"
    up_idx = next(i for i, cmd in enumerate(cmds) if cmd[-2:] == ["up", "-d"])
    assert recreate_idx > up_idx


def test_registry_mode_raises_before_any_compose_call_when_env_production_missing(
    stubbed_start, _mode_wiring_collab
):
    """Neither .env.users nor .env present -- ensure_env_production raises
    its registry-mode "not found" error before compose ever runs."""
    config = _web_terminals_config("registry")
    stubbed_start.config = config
    stubbed_start.files = []

    with pytest.raises(RuntimeError, match="not found"):
        stubbed_start.start(detached=False)

    assert _mode_wiring_collab == []  # no compose subprocess ever ran


def test_local_mode_unresolvable_render_raises_before_any_compose_call(
    stubbed_start, tmp_path, _mode_wiring_collab
):
    """A user referencing a render absent from the catalog must raise via
    resolve_cards(strict=True) before build_render_images or any compose
    call -- surfacing actionably instead of an opaque unbuilt-tag failure at
    `compose up` (the reviewer integration note from task 3.2).

    The collect-all pass now asks this question one step ahead of the
    preflight that used to raise it, so the refusal arrives in the aggregate
    frame. The render is still named, which is the property that matters."""
    (tmp_path / ".env").write_text("FOO=bar\n", encoding="utf-8")
    config = _web_terminals_config(
        "local", users=[{"name": "alice", "index": 0, "tier": "no-such-render"}]
    )
    stubbed_start.config = config
    stubbed_start.files = []

    with pytest.raises(UnmetPreconditionsError, match="no-such-render"):
        stubbed_start.start(detached=False)

    assert _mode_wiring_collab == []  # no compose subprocess ever ran


def test_local_mode_verifies_renders_then_ensure_env_production_then_build_then_compose(
    stubbed_start, monkeypatch, _mode_wiring_collab
):
    """The local-mode preflight order is load-bearing: check every render has
    the render `osprey build` wrote FIRST, then ensure_env_production, then
    build the image, then compose. ensure_env_production's claude_code
    credential sweep reads each rendered render's config.yml, so a deploy
    missing one has to be refused before that sweep runs (and long before any
    compose call). A spy on verify_renders (overriding the fixture's
    inert stub) proves the wiring line actually runs it -- and runs it BEFORE
    build_render_images, which needs the rendered context to exist.

    The collect-all pass asks the same render question once more, ahead of the
    preflight, which is why the spy sees a third call. It only reads, so the
    extra call changes nothing about the deployment -- and the preflight below
    it still runs unchanged, which is the property the rest of this order
    pins."""
    order: list[str] = []
    config = _web_terminals_config("local")
    stubbed_start.config = config
    stubbed_start.files = []
    monkeypatch.setattr(
        provision,
        "ensure_env_production",
        lambda cfg, root: order.append("ensure_env_production"),
    )
    monkeypatch.setattr(
        provision,
        "verify_renders",
        lambda cfg, resolved_users, repo_root=None: order.append("verify_renders"),
    )

    def _fake_build(_cfg, _resolved_users, _dev_mode, _env):
        order.append("build_render_images")

    monkeypatch.setattr(provision, "build_render_images", _fake_build)
    scoped(
        monkeypatch,
        container_lifecycle,
        "subprocess",
        run=lambda *a, **k: order.append("compose") or completed(returncode=0),
    )
    scoped(
        monkeypatch,
        "osprey.deployment.subprocess_capture",
        "subprocess",
        run=lambda *a, **k: order.append("compose") or completed(returncode=0),
    )

    stubbed_start.start(detached=False)

    # The collect-all pass reads the renders first (and nothing else -- it
    # probes .env.users generation rather than calling ensure_env_production).
    # The fail-fast _start_stack preflight then runs the render check +
    # ensure_env_production once BEFORE the image-build stage, and
    # deploy_up_web_terminals re-runs the same (idempotent) pair; then exactly
    # three compose calls (the stale-container `rm -f` preflight, the web
    # `up -d`, then the advisory nginx config reload; no deployed_services, no
    # pull in local mode).
    assert order == [
        "verify_renders",
        "verify_renders",
        "ensure_env_production",
        "verify_renders",
        "ensure_env_production",
        "build_render_images",
        "compose",
        "compose",
        "compose",
    ]


def test_local_mode_passes_resolve_cards_output_to_build_render_images(
    stubbed_start, monkeypatch, tmp_path, _mode_wiring_collab
):
    """build_render_images must receive resolve_cards(strict=True)'s own
    output, not some other user-list shape -- confirmed by asserting the
    resolved render/project fields it actually threads through."""
    (tmp_path / ".env").write_text("FOO=bar\n", encoding="utf-8")
    config = _web_terminals_config(
        "local",
        users=[{"name": "alice", "index": 0}],  # no explicit render -> falls back to "ops"
    )
    stubbed_start.config = config
    stubbed_start.files = []
    # This test's roster is non-empty (unlike the other mode-wiring tests), so
    # seed_user_containers would actually attempt to seed -- stub it out, its
    # own coverage lives in tests/deployment/web_terminals/.
    monkeypatch.setattr(provision, "seed_user_containers", lambda cfg, env=None: None)

    captured_users = []

    def _fake_build(_cfg, resolved_users, _dev_mode, _env):
        captured_users.extend(resolved_users)

    monkeypatch.setattr(provision, "build_render_images", _fake_build)

    stubbed_start.start(detached=False)

    assert len(captured_users) == 1
    assert captured_users[0]["name"] == "alice"
    assert captured_users[0]["render"] == "ops"
    assert captured_users[0]["project"] == "ops-app"


def test_registry_mode_never_calls_build_render_images(
    stubbed_start, monkeypatch, tmp_path, _mode_wiring_collab
):
    (tmp_path / ".env.users").write_text("", encoding="utf-8")
    config = _web_terminals_config("registry")
    stubbed_start.config = config
    stubbed_start.files = []

    build_calls = []
    monkeypatch.setattr(
        provision,
        "build_render_images",
        lambda *a, **k: build_calls.append(a),
    )

    stubbed_start.start(detached=False)

    assert build_calls == []


def test_registry_mode_never_verifies_renders(
    stubbed_start, monkeypatch, tmp_path, _mode_wiring_collab
):
    """The render-render check is a local-mode-only step (registry mode pulls
    prebuilt images and needs no render at all) -- it must never run on the
    registry path, mirroring the build_render_images guard. A recording spy
    overrides the fixture's inert stub so a stray call would be caught, not
    swallowed."""
    (tmp_path / ".env.users").write_text("", encoding="utf-8")
    config = _web_terminals_config("registry")
    stubbed_start.config = config
    stubbed_start.files = []

    render_calls = []
    monkeypatch.setattr(
        provision,
        "verify_renders",
        lambda *a, **k: render_calls.append(a),
    )

    stubbed_start.start(detached=False)

    assert render_calls == []


def test_registry_mode_calls_ensure_env_production_before_pull_before_up(
    stubbed_start, monkeypatch, _mode_wiring_collab
):
    order: list[str] = []
    config = _web_terminals_config("registry")
    stubbed_start.config = config
    stubbed_start.files = []
    monkeypatch.setattr(
        provision,
        "ensure_env_production",
        lambda cfg, root: order.append("ensure_env_production"),
    )

    def _fake_run(cmd, **kwargs):
        if "rm" in cmd:
            order.append("rm")
        elif "--force-recreate" in cmd:
            order.append("nginx_recreate")
        else:
            order.append("pull" if "pull" in cmd else "up")
        return completed(returncode=0)

    scoped(monkeypatch, container_lifecycle, "subprocess", run=_fake_run)
    scoped(monkeypatch, "osprey.deployment.subprocess_capture", "subprocess", run=_fake_run)

    stubbed_start.start(detached=False)

    # Twice before any compose call: once from _start_stack's fail-fast preflight
    # (pre-image-build), once from deploy_up_web_terminals' own idempotent run.
    assert order == [
        "ensure_env_production",
        "ensure_env_production",
        "rm",
        "pull",
        "up",
        "nginx_recreate",
    ]


def test_post_up_hook_order_is_linger_then_seed_then_verify(
    stubbed_start, monkeypatch, tmp_path, _mode_wiring_collab
):
    (tmp_path / ".env.users").write_text("", encoding="utf-8")
    config = _web_terminals_config("registry")
    stubbed_start.config = config
    stubbed_start.files = []

    order: list[str] = []
    monkeypatch.setattr(provision, "enable_linger", lambda cfg, run_env: order.append("linger"))
    monkeypatch.setattr(
        provision,
        "seed_user_containers",
        lambda cfg, env=None: order.append("seed"),
    )
    monkeypatch.setattr(
        provision, "run_verify_script", lambda root, run_env: order.append("verify")
    )

    stubbed_start.start(detached=False)

    assert order == ["linger", "seed", "verify"]


def test_start_runs_verify_script_when_present_ignoring_exit_code(
    stubbed_start, monkeypatch, tmp_path, _mode_wiring_collab
):
    """A nonzero verify.sh exit must not propagate out of `osprey up` --
    advisory only, per the script's own convention and run_verify_script's
    contract."""
    (tmp_path / ".env.users").write_text("", encoding="utf-8")
    scripts_dir = tmp_path / "ops" / "scripts"
    scripts_dir.mkdir(parents=True)
    verify_path = scripts_dir / "verify.sh"
    verify_path.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")

    config = _web_terminals_config("registry")
    stubbed_start.config = config
    stubbed_start.files = []

    def _fake_run(cmd, **kwargs):
        _mode_wiring_collab.append({"cmd": list(cmd), "env": kwargs.get("env")})
        is_verify_call = cmd[:1] == ["bash"]
        return completed(returncode=1 if is_verify_call else 0)

    scoped(monkeypatch, container_lifecycle, "subprocess", run=_fake_run)
    scoped(monkeypatch, "osprey.deployment.subprocess_capture", "subprocess", run=_fake_run)

    # Must not raise, despite verify.sh exiting 1.
    stubbed_start.start(detached=False)

    verify_calls = [c for c in _mode_wiring_collab if c["cmd"][:1] == ["bash"]]
    assert len(verify_calls) == 1
    assert verify_calls[0]["cmd"] == ["bash", str(verify_path)]


def test_start_skips_verify_script_silently_when_absent(
    stubbed_start, tmp_path, _mode_wiring_collab
):
    (tmp_path / ".env.users").write_text("", encoding="utf-8")
    config = _web_terminals_config("registry")
    stubbed_start.config = config
    stubbed_start.files = []

    stubbed_start.start(detached=False)

    assert not any(c["cmd"][:1] == ["bash"] for c in _mode_wiring_collab)


# ---------------------------------------------------------------------------
# Shared-disk preflight (task 3.7) -- ports retired deploy.sh step 2b: abort
# before any compose invocation if modules.shared_disk.host_path is
# configured but missing on this host.
# ---------------------------------------------------------------------------


def test_shared_disk_preflight_module_absent_is_noop():
    container_lifecycle._check_shared_disk_preflight({})  # must not raise


@pytest.mark.parametrize(
    "config",
    [
        {"modules": {"shared_disk": {"enabled": False, "host_path": "/does/not/exist"}}},
        {"modules": {"shared_disk": None}},
        {"modules": None},
    ],
)
def test_shared_disk_preflight_disabled_or_null_is_noop(config):
    container_lifecycle._check_shared_disk_preflight(config)  # must not raise


def test_shared_disk_preflight_enabled_without_host_path_is_noop():
    """enabled=True but no host_path configured -- nothing to check."""
    config = {"modules": {"shared_disk": {"enabled": True}}}
    container_lifecycle._check_shared_disk_preflight(config)  # must not raise


def test_shared_disk_preflight_existing_dir_passes(tmp_path):
    config = {"modules": {"shared_disk": {"enabled": True, "host_path": str(tmp_path)}}}
    container_lifecycle._check_shared_disk_preflight(config)  # must not raise


def test_shared_disk_preflight_missing_path_raises_actionably(tmp_path):
    missing = tmp_path / "no-such-mount"
    config = {"modules": {"shared_disk": {"enabled": True, "host_path": str(missing)}}}

    with pytest.raises(RuntimeError, match="does not exist on this server"):
        container_lifecycle._check_shared_disk_preflight(config)


def test_shared_disk_preflight_path_is_a_file_not_dir_raises(tmp_path):
    """A host_path that exists but is a file (not a directory) is also invalid --
    a bind mount needs a directory, matching the retired shell check's `[[ ! -d ]]`."""
    path_is_file = tmp_path / "not-a-directory"
    path_is_file.write_text("", encoding="utf-8")
    config = {"modules": {"shared_disk": {"enabled": True, "host_path": str(path_is_file)}}}

    with pytest.raises(RuntimeError, match="does not exist on this server"):
        container_lifecycle._check_shared_disk_preflight(config)


def test_start_raises_before_any_compose_call_when_shared_disk_missing(
    stubbed_start, captured_argv, tmp_path
):
    """Wired into _start_stack: a missing shared_disk host_path aborts before the
    plain services path reaches subprocess.run."""
    missing = tmp_path / "no-such-mount"
    stubbed_start.config = {
        "deployed_services": ["event_dispatcher"],
        "modules": {"shared_disk": {"enabled": True, "host_path": str(missing)}},
    }

    with pytest.raises(RuntimeError, match="does not exist on this server"):
        stubbed_start.start(detached=True)

    assert "cmd" not in captured_argv


@pytest.mark.usefixtures("captured_web_runs")
def test_web_deploy_raises_before_any_compose_call_when_shared_disk_missing(
    stubbed_start, tmp_path
):
    """Wired into _start_stack: a missing shared_disk host_path aborts before the
    web-terminals path (which also reaches compose via deploy_up_web_terminals)."""
    missing = tmp_path / "no-such-mount"
    stubbed_start.config = {
        "deployed_services": [],
        "modules": {
            "web_terminals": _web_terminals_on(),
            "shared_disk": {"enabled": True, "host_path": str(missing)},
        },
    }
    stubbed_start.files = []

    with pytest.raises(RuntimeError, match="does not exist on this server"):
        stubbed_start.start(detached=False)


# ---------------------------------------------------------------------------
# COMPOSE_PROJECT_NAME pinning on the plain (non-web) deploy paths
#
# The web path already pins it (see test_web_deploy_pins_compose_project_name).
# These lock in that _start_stack's plain branch and clean_deployment route their
# runtime env through runtime_env() too. Without the pin, compose derives the
# project from the first -f file's directory (the shared "services" project), so
# one deploy's up/down adopts and destroys a sibling deploy's containers and
# volumes.
# ---------------------------------------------------------------------------


def test_start_plain_pins_compose_project_name(stubbed_start, captured_argv):
    """_start_stack's plain (non-web) branch runs compose under a pinned project."""
    stubbed_start.start(detached=True)
    assert captured_argv["env"] is not None
    # captured_argv's config carries no project_name/project_root -> the
    # resolve_project_name fallback, but crucially it is PINNED, not inherited.
    assert captured_argv["env"]["COMPOSE_PROJECT_NAME"] == "unnamed-project"


def test_clean_deployment_pins_compose_project_name(monkeypatch, tmp_path):
    """compose_generator.clean_deployment's down/rmi invocations must also be
    pinned — an unpinned `down --volumes` would target the shared project."""
    monkeypatch.chdir(tmp_path)
    from osprey.deployment import compose_generator

    monkeypatch.setattr(
        compose_generator, "get_runtime_command", lambda config: ["docker", "compose"]
    )
    envs: list = []
    monkeypatch.setattr(
        compose_generator,
        "run_captured",
        lambda cmd, env=None, **k: envs.append(env) or completed(),
    )
    compose_generator.clean_deployment(["docker-compose.yml"], {"project_name": "myproj"})
    assert envs, "clean_deployment ran no compose commands"
    for env in envs:
        assert env is not None and env["COMPOSE_PROJECT_NAME"] == "myproj"


# ---------------------------------------------------------------------------
# Defect A: build/create split — never `up --build` in one invocation
#
# Under Docker's containerd image store, `compose up --build` can build a
# local-only tag and then fail container-create with "No such image" in the same
# call. Wherever a build is intended, run `compose build` first, then
# `up --no-build` -- a build and a `create` never share one invocation. The path
# that leaves the build to compose is the detached non-dev one, which is still
# there to return when compose is done, so its implicit build-on-up still covers
# a build-only service with no published upstream tag.
# ---------------------------------------------------------------------------


def test_start_dev_mode_splits_build_from_up(stubbed_start, monkeypatch, tmp_path):
    """--dev must not produce a single `up --build`; it must be `build` then
    `up --no-build`."""
    monkeypatch.chdir(tmp_path)
    stubbed_start.config = {"deployed_services": ["event_dispatcher"]}
    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    monkeypatch.setattr(container_lifecycle, "_ensure_service_tokens", lambda *a, **k: None)
    monkeypatch.setattr(container_lifecycle, "_build_project_image", lambda *a, **k: None)
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config: ["docker", "compose"]
    )
    runs: list = []
    scoped(
        monkeypatch,
        container_lifecycle,
        "subprocess",
        run=lambda cmd, env=None, **k: runs.append(cmd) or completed(),
    )
    scoped(
        monkeypatch,
        "osprey.deployment.subprocess_capture",
        "subprocess",
        run=lambda cmd, env=None, **k: runs.append(cmd) or completed(),
    )
    scoped(
        monkeypatch,
        "osprey.deployment.subprocess_capture",
        "subprocess",
        Popen=_fake_popen(lambda cmd, env: runs.append(cmd)),
    )
    stubbed_start.start(detached=True, dev_mode=True)

    joined = [" ".join(c) for c in runs]
    # No single invocation combines `up` with `--build`.
    assert not any("up" in c and "--build" in c for c in runs)
    # A standalone `build` ran, and a subsequent `up --no-build`.
    assert any(c[-1] == "build" for c in runs), joined
    assert any("up" in c and "--no-build" in c for c in runs), joined


_EXEC_MARKER = ["<execvpe>"]


def _attached_start_stubs(stubbed_start, monkeypatch, tmp_path, runs, execd):
    """The collaborator set every attached-``_start_stack`` argv test shares.

    Records each compose child argv into *runs* -- including a marker for the
    ``execvpe`` hand-off, so the order of the build against the exec is a fact
    of one list -- and the exec'd argv into *execd*.
    """
    monkeypatch.chdir(tmp_path)
    stubbed_start.config = {"deployed_services": ["event_dispatcher"]}
    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    monkeypatch.setattr(container_lifecycle, "_ensure_service_tokens", lambda *a, **k: None)
    monkeypatch.setattr(container_lifecycle, "_build_project_image", lambda *a, **k: None)
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config: ["docker", "compose"]
    )
    scoped(
        monkeypatch,
        container_lifecycle,
        "subprocess",
        run=lambda cmd, env=None, **k: runs.append(list(cmd)) or completed(),
    )
    scoped(
        monkeypatch,
        "osprey.deployment.subprocess_capture",
        "subprocess",
        run=lambda cmd, env=None, **k: runs.append(list(cmd)) or completed(),
    )
    scoped(
        monkeypatch,
        "osprey.deployment.subprocess_capture",
        "subprocess",
        Popen=_fake_popen(lambda cmd, env: runs.append(list(cmd))),
    )
    monkeypatch.setattr(
        container_lifecycle.os,
        "execvpe",
        lambda file, args, env: runs.append(_EXEC_MARKER) or execd.update(args=list(args)),
    )


def test_an_attached_start_splits_the_build_from_the_up(stubbed_start, monkeypatch, tmp_path):
    """A non-dev start without ``-d`` builds in a step of its own, then execs
    ``up --no-build``.

    The exec never returns, so anything that has to happen once the images are
    built has to happen before it -- an implementation that leaves the build to
    compose's build-on-up has no process left to do it in.
    """
    runs: list = []
    execd: dict = {}
    _attached_start_stubs(stubbed_start, monkeypatch, tmp_path, runs, execd)

    stubbed_start.start(detached=False)

    joined = [" ".join(c) for c in runs]
    assert any(c[-1] == "build" for c in runs), joined
    assert "up" in execd["args"], execd
    assert "--no-build" in execd["args"], execd
    assert "--build" not in execd["args"], execd
    build_at = next(i for i, c in enumerate(runs) if c[-1] == "build")
    exec_at = next(i for i, c in enumerate(runs) if c is _EXEC_MARKER)
    assert build_at < exec_at, joined


def test_an_attached_start_on_a_prebuilt_host_builds_nothing(stubbed_start, monkeypatch, tmp_path):
    """A host that declares its images prebuilt has no build tooling, so the
    attached shape must not be what gives it a build step."""
    monkeypatch.setenv("OSPREY_PREBUILT_IMAGES", "1")
    runs: list = []
    execd: dict = {}
    _attached_start_stubs(stubbed_start, monkeypatch, tmp_path, runs, execd)

    stubbed_start.start(detached=False)

    joined = [" ".join(c) for c in runs]
    assert not any(c[-1] == "build" for c in runs), joined
    assert "up" in execd["args"], execd
    assert "--no-build" in execd["args"], execd


def test_a_detached_non_dev_start_still_leaves_the_build_to_the_up(
    stubbed_start, monkeypatch, tmp_path
):
    """A detached start returns, so compose's implicit build-on-up -- which is
    what covers a build-only service with no published upstream tag to pull --
    stays its build."""
    runs: list = []
    execd: dict = {}
    _attached_start_stubs(stubbed_start, monkeypatch, tmp_path, runs, execd)

    stubbed_start.start(detached=True)

    joined = [" ".join(c) for c in runs]
    assert not any(c[-1] == "build" for c in runs), joined
    ups = [c for c in runs if "up" in c]
    assert ups, joined
    assert "--build" not in ups[-1], joined
    assert "--no-build" not in ups[-1], joined


# ---------------------------------------------------------------------------
# An image override keeps its service out of the build
#
# Compose tags a build with the service's `image:`, so building a service whose
# `OSPREY_<SERVICE>_IMAGE` names another image would produce OSPREY's recipe
# under the operator's name. The start reads the rendered `${VAR:-default}`
# lines and holds such a service out of every build it makes.
# ---------------------------------------------------------------------------

_TWO_BUILDABLE_SERVICES = """\
services:
  event-dispatcher:
    image: ${OSPREY_DISPATCH_IMAGE:-p-dispatch:local}
    build:
      context: ./build/services/event_dispatcher
  virtual-accelerator:
    image: ${OSPREY_VA_IMAGE:-p-va:local}
    build:
      context: ./build/services/virtual_accelerator
  postgresql:
    image: postgres:16
  archiver-recorder:
    image: ${OSPREY_VA_IMAGE:?set OSPREY_VA_IMAGE}
"""

_ONLY_THE_VA_BUILDS = """\
services:
  virtual-accelerator:
    image: ${OSPREY_VA_IMAGE:-p-va:local}
    build:
      context: ./build/services/virtual_accelerator
  postgresql:
    image: postgres:16
"""


def _write_compose(root: Path, text: str, name: str = "docker-compose.yml") -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_compose_build_selection_holds_a_service_whose_override_names_another_image(tmp_path):
    _write_compose(tmp_path, _TWO_BUILDABLE_SERVICES)

    selection = container_lifecycle._compose_build_selection(
        ["docker-compose.yml"], tmp_path, {"OSPREY_VA_IMAGE": "reg.example.org/va:1"}
    )

    assert selection.build == ("event-dispatcher",)
    assert selection.held == {"virtual-accelerator": ("OSPREY_VA_IMAGE", "reg.example.org/va:1")}


@pytest.mark.parametrize(
    "override",
    [
        pytest.param("p-va:local", id="its-own-image"),
        # ``:-`` substitutes the default for an empty value, so nothing is held.
        pytest.param("", id="empty"),
    ],
)
def test_compose_build_selection_builds_a_service_whose_override_leaves_its_own_image(
    tmp_path, override
):
    _write_compose(tmp_path, _TWO_BUILDABLE_SERVICES)

    selection = container_lifecycle._compose_build_selection(
        ["docker-compose.yml"], tmp_path, {"OSPREY_VA_IMAGE": override}
    )

    assert selection.build == ("event-dispatcher", "virtual-accelerator")
    assert selection.held == {}


def test_compose_build_selection_skips_an_unreadable_document(tmp_path):
    _write_compose(tmp_path, "services: [unclosed\n", name="broken.yml")
    _write_compose(tmp_path, _ONLY_THE_VA_BUILDS)

    selection = container_lifecycle._compose_build_selection(
        ["missing.yml", "broken.yml", "docker-compose.yml"], tmp_path, {}
    )

    assert selection.build == ("virtual-accelerator",)
    assert selection.held == {}


def test_an_attached_start_does_not_build_a_service_running_an_overridden_image(
    stubbed_start, monkeypatch, tmp_path
):
    """The build names every buildable service except the held one."""
    runs: list = []
    execd: dict = {}
    _attached_start_stubs(stubbed_start, monkeypatch, tmp_path, runs, execd)
    _write_compose(tmp_path, _TWO_BUILDABLE_SERVICES)
    monkeypatch.setenv("OSPREY_VA_IMAGE", "reg.example.org/va:1")

    stubbed_start.start(detached=False)

    joined = [" ".join(c) for c in runs]
    builds = [c for c in runs if "build" in c and "up" not in c]
    assert builds, joined
    assert builds[-1][-2:] == ["build", "event-dispatcher"], joined
    for c in runs:
        if c is _EXEC_MARKER or "build" not in c:
            continue
        assert "virtual-accelerator" not in c[c.index("build") :], joined
    assert "--no-build" in execd["args"], execd


def test_a_detached_start_builds_in_its_own_step_when_an_override_holds_a_service(
    stubbed_start, monkeypatch, tmp_path
):
    """Compose's build-on-up cannot leave one service out, so the start builds."""
    runs: list = []
    execd: dict = {}
    _attached_start_stubs(stubbed_start, monkeypatch, tmp_path, runs, execd)
    _write_compose(tmp_path, _TWO_BUILDABLE_SERVICES)
    monkeypatch.setenv("OSPREY_VA_IMAGE", "reg.example.org/va:1")

    stubbed_start.start(detached=True)

    joined = [" ".join(c) for c in runs]
    assert any(c[-2:] == ["build", "event-dispatcher"] for c in runs), joined
    ups = [c for c in runs if "up" in c]
    assert ups, joined
    assert "--no-build" in ups[-1], joined


def test_a_start_whose_every_build_is_held_runs_no_build_step(stubbed_start, monkeypatch, tmp_path):
    runs: list = []
    execd: dict = {}
    _attached_start_stubs(stubbed_start, monkeypatch, tmp_path, runs, execd)
    _write_compose(tmp_path, _ONLY_THE_VA_BUILDS)
    monkeypatch.setenv("OSPREY_VA_IMAGE", "reg.example.org/va:1")

    stubbed_start.start(detached=True)

    joined = [" ".join(c) for c in runs]
    assert not any("build" in c and "up" not in c for c in runs), joined
    ups = [c for c in runs if "up" in c]
    assert ups, joined
    assert "--no-build" in ups[-1], joined


# ---------------------------------------------------------------------------
# Stale-container preflight — self-healing `osprey up`
#
# An aborted deploy leaves containers wedged in created/exited state, and
# Docker Desktop reserves published host ports at container CREATE time — so
# the next `up` collides with its own ghost ("address already in use" with
# nothing listening on the port). Every up path first runs a service-scoped
# `rm -f` (removes only non-running containers; running containers and
# volumes untouched; exit-0 no-op on a clean stack). The plain path's `up`
# additionally carries --remove-orphans; the web path must NOT — its two
# invocations share one COMPOSE_PROJECT_NAME, so orphan-removal in either
# would destroy the other stack's containers as "orphans".
# ---------------------------------------------------------------------------


@pytest.fixture
def captured_plain_runs(stubbed_start, monkeypatch, tmp_path):
    """Plain (non-web) _start_stack with every subprocess.run argv captured in order."""
    calls: list[list[str]] = []
    monkeypatch.chdir(tmp_path)
    stubbed_start.config = {"deployed_services": ["event_dispatcher"]}
    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    monkeypatch.setattr(container_lifecycle, "_ensure_service_tokens", lambda *a, **k: None)
    monkeypatch.setattr(container_lifecycle, "_build_project_image", lambda *a, **k: None)
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config: ["docker", "compose"]
    )
    scoped(
        monkeypatch,
        container_lifecycle,
        "subprocess",
        run=lambda cmd, env=None, **k: calls.append(list(cmd)) or completed(),
    )
    scoped(
        monkeypatch,
        "osprey.deployment.subprocess_capture",
        "subprocess",
        run=lambda cmd, env=None, **k: calls.append(list(cmd)) or completed(),
    )
    return calls


def test_start_runs_stale_container_preflight_before_up(stubbed_start, captured_plain_runs):
    stubbed_start.start(detached=True)

    rm_idx = next(i for i, c in enumerate(captured_plain_runs) if c[-2:] == ["rm", "-f"])
    up_idx = next(i for i, c in enumerate(captured_plain_runs) if "up" in c)
    assert rm_idx < up_idx
    # Scoped to this deploy's own compose files — and it is `rm`, never a
    # `down` (which would stop running containers).
    rm_cmd = captured_plain_runs[rm_idx]
    assert _addresses(rm_cmd, "docker-compose.yml")
    assert "down" not in rm_cmd


def test_start_preflight_never_stops_or_removes_volumes(stubbed_start, captured_plain_runs):
    """`rm -f` must stay surgical: no -s/--stop (would touch running
    containers) and no -v/--volumes (destroying state is clean/rebuild's job)."""
    stubbed_start.start(detached=True)

    rm_cmd = next(c for c in captured_plain_runs if c[-2:] == ["rm", "-f"])
    for forbidden in ("-s", "--stop", "-v", "--volumes"):
        assert forbidden not in rm_cmd


def test_start_plain_up_carries_remove_orphans(stubbed_start, captured_plain_runs):
    stubbed_start.start(detached=True)

    up_cmd = next(c for c in captured_plain_runs if "up" in c)
    assert "--remove-orphans" in up_cmd


def test_web_deploy_preflights_rm_and_never_remove_orphans(stubbed_start, captured_web_runs):
    stubbed_start.start(detached=False)

    cmds = [c["cmd"] for c in captured_web_runs["calls"]]
    rm_idx = next(i for i, c in enumerate(cmds) if c[-2:] == ["rm", "-f"])
    up_idx = next(i for i, c in enumerate(cmds) if "up" in c)
    assert rm_idx < up_idx
    for cmd in cmds:
        assert "--remove-orphans" not in cmd


def test_combined_deploy_each_stack_gets_its_own_rm_preflight(
    stubbed_start, captured_combined_runs
):
    stubbed_start.start(detached=False)

    cmds = [c["cmd"] for c in captured_combined_runs["calls"]]
    rm_calls = [c for c in cmds if c[-2:] == ["rm", "-f"]]
    assert len(rm_calls) == 2
    assert any(_addresses(c, "docker-compose.yml") for c in rm_calls)
    assert any(_addresses(c, "docker-compose.web.yml") for c in rm_calls)
    # The two stacks' files are never merged into one rm argv, and the
    # shared-project path never orphan-removes.
    for c in rm_calls:
        assert not (_addresses(c, "docker-compose.yml") and _addresses(c, "docker-compose.web.yml"))
    for c in cmds:
        assert "--remove-orphans" not in c


def test_web_services_dev_mode_splits_build_from_up(stubbed_start, monkeypatch, tmp_path):
    """The web path's backend-services stack: --dev builds then ups --no-build,
    never `up --build` in one call. Needs a non-empty deployed_services (the
    services block is guarded on it), which captured_web_runs lacks."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env.users").write_text("", encoding="utf-8")
    stubbed_start.config = {
        "deployed_services": ["event_dispatcher"],
        "modules": {"web_terminals": _web_terminals_on()},
    }
    stubbed_start.files = ["build/services/docker-compose.yml"]
    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    monkeypatch.setattr(container_lifecycle, "_ensure_service_tokens", lambda *a, **k: None)
    monkeypatch.setattr(container_lifecycle, "_build_project_image", lambda *a, **k: None)
    monkeypatch.setattr(provision, "write_web_terminal_artifacts", lambda *a, **k: [])
    monkeypatch.setattr(provision, "enable_linger", lambda *a, **k: None)
    monkeypatch.setattr(provision, "seed_user_containers", lambda *a, **k: None)
    monkeypatch.setattr(provision, "run_verify_script", lambda *a, **k: None)
    monkeypatch.setattr(provision, "get_runtime_command", lambda config: ["docker", "compose"])
    monkeypatch.setattr(postup_hooks, "get_runtime_command", lambda config: ["docker", "compose"])
    # The post-up reachability probe answers, as in captured_web_runs: left real it
    # dials this host's gateway port and takes another path when nothing listens.
    monkeypatch.setattr(postup_hooks, "_host_port_answers", lambda url, attempts, delay: True)
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config: ["docker", "compose"]
    )
    runs: list = []

    def _fake_run(cmd, env=None, **k):  # noqa: ARG001 - subprocess.run's keywords
        runs.append(list(cmd))
        return completed(returncode=0)

    scoped(monkeypatch, container_lifecycle, "subprocess", run=_fake_run)
    scoped(monkeypatch, "osprey.deployment.subprocess_capture", "subprocess", run=_fake_run)
    scoped(
        monkeypatch,
        "osprey.deployment.subprocess_capture",
        "subprocess",
        Popen=_fake_popen(lambda cmd, env: runs.append(cmd)),
    )
    stubbed_start.start(detached=True, dev_mode=True)

    # The services-stack invocations (the ones carrying the services compose file).
    svc = [c for c in runs if _addresses(c, "docker-compose.yml")]
    assert not any("up" in c and "--build" in c for c in svc)
    assert any(c[-1] == "build" for c in svc), [" ".join(c) for c in svc]
    assert any("up" in c and "--no-build" in c for c in svc), [" ".join(c) for c in svc]


def test_web_services_start_does_not_build_a_service_running_an_overridden_image(
    stubbed_start, monkeypatch, tmp_path
):
    """The web path's services stack holds an overridden service out of its build.

    Non-dev, so without the override this stack would have no build step at all.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env.users").write_text("", encoding="utf-8")
    _write_compose(tmp_path, _TWO_BUILDABLE_SERVICES, name="build/services/docker-compose.yml")
    monkeypatch.setenv("OSPREY_VA_IMAGE", "reg.example.org/va:1")
    stubbed_start.config = {
        "deployed_services": ["event_dispatcher", "virtual_accelerator"],
        "modules": {"web_terminals": _web_terminals_on()},
    }
    stubbed_start.files = ["build/services/docker-compose.yml"]
    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    monkeypatch.setattr(container_lifecycle, "_ensure_service_tokens", lambda *a, **k: None)
    monkeypatch.setattr(container_lifecycle, "_build_project_image", lambda *a, **k: None)
    monkeypatch.setattr(provision, "write_web_terminal_artifacts", lambda *a, **k: [])
    monkeypatch.setattr(provision, "enable_linger", lambda *a, **k: None)
    monkeypatch.setattr(provision, "seed_user_containers", lambda *a, **k: None)
    monkeypatch.setattr(provision, "run_verify_script", lambda *a, **k: None)
    monkeypatch.setattr(provision, "get_runtime_command", lambda config: ["docker", "compose"])
    monkeypatch.setattr(postup_hooks, "get_runtime_command", lambda config: ["docker", "compose"])
    # The post-up reachability probe answers, as in captured_web_runs: left real it
    # dials this host's gateway port and takes another path when nothing listens.
    monkeypatch.setattr(postup_hooks, "_host_port_answers", lambda url, attempts, delay: True)
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config: ["docker", "compose"]
    )
    runs: list = []

    def _fake_run(cmd, env=None, **k):  # noqa: ARG001 - subprocess.run's keywords
        runs.append(list(cmd))
        return completed(returncode=0)

    scoped(monkeypatch, container_lifecycle, "subprocess", run=_fake_run)
    scoped(monkeypatch, "osprey.deployment.subprocess_capture", "subprocess", run=_fake_run)
    scoped(
        monkeypatch,
        "osprey.deployment.subprocess_capture",
        "subprocess",
        Popen=_fake_popen(lambda cmd, env: runs.append(list(cmd))),
    )
    stubbed_start.start(detached=True)

    svc = [c for c in runs if _addresses(c, "docker-compose.yml")]
    joined = [" ".join(c) for c in svc]
    builds = [c for c in svc if "build" in c and "up" not in c]
    assert [c[-2:] for c in builds] == [["build", "event-dispatcher"]], joined
    assert any("up" in c and "--no-build" in c for c in svc), joined


# ---------------------------------------------------------------------------
# _project_image_build_cmd -- com.osprey.project label + OSPREY_DEV build-arg
# (task 2.5). The label lets a later `nuke` verify a tag belongs to this
# deployment before removing it (matching the render build path); OSPREY_DEV=1
# is added iff --dev, mirroring the render dev path.
# ---------------------------------------------------------------------------


def test_project_image_build_cmd_carries_project_label():
    cmd = container_lifecycle._project_image_build_cmd(
        {"project_name": "myfacility"}, "docker", "/proj"
    )
    assert "--label" in cmd
    assert "com.osprey.project=myfacility" in cmd
    # The label value tracks resolve_project_name (normalized), same as the tag.
    assert f"{cmd[cmd.index('-t') + 1]}" == "myfacility:local"
    assert cmd[-1] == "/proj"  # context stays last


def test_project_image_build_cmd_non_dev_omits_osprey_dev_build_arg():
    cmd = container_lifecycle._project_image_build_cmd(
        {"project_name": "myfacility"}, "docker", "/proj", dev_mode=False
    )
    assert "OSPREY_DEV=1" not in cmd
    assert not any(str(a) == "OSPREY_DEV=1" for a in cmd)


def test_project_image_build_cmd_dev_adds_osprey_dev_build_arg():
    cmd = container_lifecycle._project_image_build_cmd(
        {"project_name": "myfacility"}, "docker", "/proj", dev_mode=True
    )
    assert "OSPREY_DEV=1" in cmd
    # Properly paired behind a --build-arg flag, with the context still last.
    assert cmd[cmd.index("OSPREY_DEV=1") - 1] == "--build-arg"
    assert cmd[-1] == "/proj"


# ---------------------------------------------------------------------------
# `--progress plain` on the project image build, docker only. The live build
# view is parsed from BuildKit's plain stream; relying on `auto` degrading to
# plain under the capture pipe would make that parse depend on undocumented
# behaviour. Podman is excluded for the same reason `with_plain_progress`
# excludes it: `podman build` has no such flag and would fail the deploy.
# ---------------------------------------------------------------------------


def test_project_image_build_cmd_pins_plain_progress_on_docker():
    cmd = container_lifecycle._project_image_build_cmd(
        {"project_name": "myfacility"}, "docker", "/proj"
    )
    assert cmd[cmd.index("--progress") + 1] == "plain"
    assert cmd[-1] == "/proj"  # the flag lands ahead of the context, not after


def test_project_image_build_cmd_omits_plain_progress_on_podman():
    cmd = container_lifecycle._project_image_build_cmd(
        {"project_name": "myfacility"}, "podman", "/proj"
    )
    assert "--progress" not in cmd
    assert cmd[-1] == "/proj"


# ---------------------------------------------------------------------------
# Site build args. The Dockerfiles have always DECLARED PIP_NO_PROXY,
# OSPREY_OFFLINE and OSPREY_SITE_CA, and no builder ever passed them: a
# deployment on a site network could only get them in by running
# `docker build` by hand. `site_image_build_args` is the one producer that
# turns the config into those flags, shared by every managed image build.
# ---------------------------------------------------------------------------


@pytest.fixture
def no_site_env(monkeypatch):
    """A host that exports none of the axis overrides.

    The overrides are named after the build args themselves (PIP_INDEX_URL and
    kin), so a developer machine that happens to export one for its own tooling
    would otherwise leak into every assertion here.
    """
    for name in compose_generator.SITE_IMAGE_AXES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("OSPREY_OFFLINE", raising=False)
    monkeypatch.delenv("OSPREY_SKIP_BROWSER", raising=False)


def _site_config(tmp_path, **extra):
    """A config declaring every site axis, with a real CA file to stage."""
    ca = tmp_path / "site-ca.pem"
    ca.write_text("-----BEGIN CERTIFICATE-----\n")
    config = {
        "project_name": "myfacility",
        "images": {
            "site_ca": str(ca),
            "pip_no_proxy": ".internal.example.org",
            "pip_index_url": "https://mirror.example.org/simple",
            "pip_extra_index_url": "https://wheels.example.org/simple",
            "base_registry": "mirror.example.org/dockerhub",
            "playwright_download_host": "https://mirror.example.org/playwright",
        },
    }
    config.update(extra)
    return config


def _build_args(cmd):
    """The ``--build-arg`` values in *cmd*, as a ``NAME -> value`` mapping."""
    return dict(
        arg.split("=", 1) for flag, arg in zip(cmd, cmd[1:], strict=False) if flag == "--build-arg"
    )


@pytest.mark.usefixtures("no_site_env")
def test_site_image_build_args_are_empty_when_nothing_is_configured(tmp_path):
    """A deployment that declares no site settings builds exactly what it did
    before these keys existed — the argv is unchanged, flag for flag."""
    assert container_lifecycle.site_image_build_args({"project_name": "x"}, tmp_path) == []


@pytest.mark.usefixtures("no_site_env")
def test_site_image_build_args_carry_every_axis(tmp_path):
    args = container_lifecycle.site_image_build_args(_site_config(tmp_path), tmp_path)

    assert _build_args(args) == {
        # The staged NAME, never the host path: COPY cannot reach outside the
        # build context, so the file is copied in under a fixed name.
        "OSPREY_SITE_CA": container_lifecycle.SITE_CA_CONTEXT_FILENAME,
        "PIP_NO_PROXY": ".internal.example.org",
        "PIP_INDEX_URL": "https://mirror.example.org/simple",
        "PIP_EXTRA_INDEX_URL": "https://wheels.example.org/simple",
        "OSPREY_BASE_REGISTRY": "mirror.example.org/dockerhub",
        "PLAYWRIGHT_DOWNLOAD_HOST": "https://mirror.example.org/playwright",
    }
    staged = tmp_path / container_lifecycle.SITE_CA_CONTEXT_FILENAME
    assert staged.read_text() == "-----BEGIN CERTIFICATE-----\n"


@pytest.mark.usefixtures("no_site_env")
def test_site_image_build_args_refuse_a_non_boolean_skip_browser(tmp_path):
    """A quoted ``"false"`` must not skip the browser by being truthy."""
    config = {"project_name": "x", "images": {"skip_browser": "false"}}
    with pytest.raises(ValueError, match=r"images\.skip_browser must be true or false"):
        container_lifecycle.site_image_build_args(config, tmp_path)


@pytest.mark.usefixtures("no_site_env")
def test_site_image_build_args_refuse_a_site_ca_that_is_not_there(tmp_path):
    """A CA the build cannot find must fail the deploy: an image built without
    it does not trust the site proxy, and says so only much later."""
    config = {"project_name": "x", "images": {"site_ca": str(tmp_path / "nope.pem")}}
    with pytest.raises(FileNotFoundError, match="images.site_ca"):
        container_lifecycle.site_image_build_args(config, tmp_path)


@pytest.mark.usefixtures("no_site_env")
def test_clear_staged_site_ca_removes_the_copy_the_build_read(tmp_path):
    """The staged CA is a copy of the operator's own bundle, living in a
    directory they keep — the project image's context IS the deployment repo —
    so it is cleared once the build has read it, like the dev wheel beside it.
    Nothing needs it to persist: the next build stages it again, which is what
    keeps a rotated certificate from being shadowed by a stale copy."""
    args = container_lifecycle.site_image_build_args(_site_config(tmp_path), tmp_path)
    staged = tmp_path / container_lifecycle.SITE_CA_CONTEXT_FILENAME
    assert staged.is_file()

    container_lifecycle.clear_staged_site_ca(args, tmp_path)

    assert not staged.exists()


@pytest.mark.usefixtures("no_site_env")
def test_clear_staged_site_ca_leaves_a_file_this_build_did_not_stage(tmp_path):
    """Keyed on the argv rather than on the name: a deployment that configures
    no CA keeps whatever it happens to keep under that name."""
    theirs = tmp_path / container_lifecycle.SITE_CA_CONTEXT_FILENAME
    theirs.write_text("the operator's own file\n")

    container_lifecycle.clear_staged_site_ca(
        container_lifecycle.site_image_build_args({"project_name": "x"}, tmp_path), tmp_path
    )

    assert theirs.read_text() == "the operator's own file\n"


@pytest.mark.usefixtures("no_site_env")
def test_the_project_image_build_stages_the_ca_then_clears_it(tmp_path, monkeypatch):
    """End to end for the one context that is not regenerable: the CA is there
    while the build runs and gone when it returns."""
    staged_while_building: list[bool] = []

    def _run(cmd, **kwargs):  # noqa: ARG001 - run_captured's argv, the rest in **kwargs
        staged_while_building.append(
            (tmp_path / container_lifecycle.SITE_CA_CONTEXT_FILENAME).is_file()
        )

    monkeypatch.setattr(container_lifecycle, "run_captured", _run)
    monkeypatch.setattr(container_lifecycle, "resolve_repo_root", lambda config: tmp_path)
    monkeypatch.setattr(container_lifecycle, "get_runtime_command", lambda config: ["docker"])

    container_lifecycle._build_project_image(
        _site_config(tmp_path, deployed_services=["dispatch_worker"]),
        False,
        {},
        build_context=tmp_path,
    )

    assert staged_while_building == [True]
    assert not (tmp_path / container_lifecycle.SITE_CA_CONTEXT_FILENAME).exists()


def _service_compose(name: str, context: str, *, stages_ca: bool) -> str:
    """A rendered service whose ``build:`` block names the staged CA, or does not.

    The shape every bundled service template renders: a context spelled relative
    to the pinned compose project directory, and the site build args the render
    resolved for it.
    """
    args = "        OSPREY_SITE_CA: osprey-site-ca.crt\n" if stages_ca else ""
    return (
        "services:\n"
        f"  {name}:\n"
        "    build:\n"
        f"      context: {context}\n"
        "      dockerfile: Dockerfile\n"
        "      args:\n"
        '        OSPREY_PROJECT_NAME: "proj"\n' + args
    )


def _staged_ca(context_dir: Path) -> Path:
    """Put a copy of the operator's bundle where a render would have staged it."""
    context_dir.mkdir(parents=True, exist_ok=True)
    staged = context_dir / container_lifecycle.SITE_CA_CONTEXT_FILENAME
    staged.write_text("-----BEGIN CERTIFICATE-----\n", encoding="utf-8")
    return staged


def test_clear_staged_service_site_ca_removes_every_context_the_render_staged(tmp_path):
    """The same rule ``clear_staged_site_ca`` states for argv, keyed on the
    rendered document: a managed service image is built by compose, so the build
    arg in the render is the only record of what OSPREY staged."""
    services = tmp_path / "build" / "services"
    services.mkdir(parents=True)
    (services / "docker-compose.qmd.yml").write_text(
        _service_compose("qmd", "./build/services/qmd", stages_ca=True), encoding="utf-8"
    )
    (services / "docker-compose.graphdb.yml").write_text(
        _service_compose("graphdb", "./build/services/graphdb", stages_ca=False),
        encoding="utf-8",
    )
    declared = _staged_ca(services / "qmd")
    theirs = _staged_ca(services / "graphdb")

    container_lifecycle.clear_staged_service_site_ca(
        ["build/services/docker-compose.qmd.yml", "build/services/docker-compose.graphdb.yml"],
        tmp_path,
    )

    assert not declared.exists()
    assert theirs.is_file()


def test_clear_staged_service_site_ca_resolves_a_context_against_the_repo_root(tmp_path):
    """``./build/services/<name>`` is relative to the PINNED project directory,
    not to the compose file's own subdirectory — which is what the comment above
    every rendered ``build:`` block says, and what compose does."""
    services = tmp_path / "build" / "services"
    services.mkdir(parents=True)
    (services / "docker-compose.qmd.yml").write_text(
        _service_compose("qmd", "./build/services/qmd", stages_ca=True), encoding="utf-8"
    )
    staged = _staged_ca(services / "qmd")
    # The trap: a reader resolving against the compose file's directory would
    # clear this one and leave the real copy behind.
    decoy = _staged_ca(services / "build" / "services" / "qmd")

    container_lifecycle.clear_staged_service_site_ca(
        ["build/services/docker-compose.qmd.yml"], tmp_path
    )

    assert not staged.exists()
    assert decoy.is_file()


def test_clear_staged_service_site_ca_ignores_a_document_it_cannot_read(tmp_path):
    """A cleanup step must never be what fails a deploy that otherwise worked."""
    services = tmp_path / "build" / "services"
    services.mkdir(parents=True)
    (services / "docker-compose.broken.yml").write_text("services: [: :\n", encoding="utf-8")
    (services / "docker-compose.qmd.yml").write_text(
        _service_compose("qmd", "./build/services/qmd", stages_ca=True), encoding="utf-8"
    )
    staged = _staged_ca(services / "qmd")

    container_lifecycle.clear_staged_service_site_ca(
        [
            "build/services/docker-compose.gone.yml",
            "build/services/docker-compose.broken.yml",
            "build/services/docker-compose.qmd.yml",
        ],
        tmp_path,
    )

    assert not staged.exists()


def test_stage_service_site_ca_restages_every_context_the_render_names(tmp_path):
    """The staging half of the rule ``clear_staged_service_site_ca`` keeps, keyed
    on the same record: a context whose rendered ``build.args`` names the staged
    file gets a fresh copy of the bundle; one that does not is left alone."""
    bundle = tmp_path / "site-ca.pem"
    bundle.write_text("-----BEGIN CERTIFICATE-----\nfresh\n", encoding="utf-8")
    services = tmp_path / "build" / "services"
    services.mkdir(parents=True)
    (services / "docker-compose.qmd.yml").write_text(
        _service_compose("qmd", "./build/services/qmd", stages_ca=True), encoding="utf-8"
    )
    (services / "docker-compose.graphdb.yml").write_text(
        _service_compose("graphdb", "./build/services/graphdb", stages_ca=False),
        encoding="utf-8",
    )
    (services / "qmd").mkdir()
    (services / "graphdb").mkdir()

    container_lifecycle.stage_service_site_ca(
        {"images": {"site_ca": str(bundle)}},
        ["build/services/docker-compose.qmd.yml", "build/services/docker-compose.graphdb.yml"],
        tmp_path,
    )

    staged = services / "qmd" / container_lifecycle.SITE_CA_CONTEXT_FILENAME
    assert staged.read_text(encoding="utf-8") == bundle.read_text(encoding="utf-8")
    assert not (services / "graphdb" / container_lifecycle.SITE_CA_CONTEXT_FILENAME).exists()


def test_stage_service_site_ca_warns_when_the_bundle_is_not_on_this_host(tmp_path, caplog):
    """The render's rule: a missing bundle is reported, not raised. Compose may
    not build the context at all (the image is cached); when it does, the build
    fails at the layer that installs the CA, which names the problem there."""
    services = tmp_path / "build" / "services"
    services.mkdir(parents=True)
    (services / "docker-compose.qmd.yml").write_text(
        _service_compose("qmd", "./build/services/qmd", stages_ca=True), encoding="utf-8"
    )
    (services / "qmd").mkdir()

    with caplog.at_level(logging.WARNING):
        container_lifecycle.stage_service_site_ca(
            {"images": {"site_ca": str(tmp_path / "gone.pem")}},
            ["build/services/docker-compose.qmd.yml"],
            tmp_path,
        )

    assert "gone.pem" in caplog.text
    assert not (services / "qmd" / container_lifecycle.SITE_CA_CONTEXT_FILENAME).exists()


def test_a_second_deploy_restages_the_ca_the_first_one_cleared(tmp_path, monkeypatch):
    """The regression: ``osprey up`` renders nothing, so the copy a render staged
    is gone after the first deploy cleared it. The compose build of the next one
    must still find the bundle in each context its rendered args name."""
    repo = tmp_path / "repo"
    services = repo / "build" / "services"
    services.mkdir(parents=True)
    (services / "qmd").mkdir()
    (repo / ".env").write_text("A=x\n", encoding="utf-8")
    bundle = tmp_path / "site-ca.pem"
    bundle.write_text("-----BEGIN CERTIFICATE-----\n", encoding="utf-8")
    (services / "docker-compose.0.yml").write_text(
        _service_compose("qmd", "./build/services/qmd", stages_ca=True), encoding="utf-8"
    )
    staged = services / "qmd" / container_lifecycle.SITE_CA_CONTEXT_FILENAME

    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    monkeypatch.setattr(container_lifecycle, "_preflight_host_ports", lambda config, files: None)
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config: ["docker", "compose"]
    )
    monkeypatch.setattr(container_lifecycle, "log_endpoint_summary", lambda config, files: None)
    monkeypatch.setattr(
        container_lifecycle,
        "_build_project_image",
        lambda config, dev, env, ctx=None, compose_files=None: None,
    )
    scoped(
        monkeypatch,
        container_lifecycle,
        "subprocess",
        run=lambda cmd, *args, **kwargs: subprocess.CompletedProcess(
            list(cmd), 0, stdout="", stderr=""
        ),
    )
    # What each compose invocation would have found in the context.
    seen: dict[str, bool] = {}

    def record(cmd, **kwargs):
        seen[list(cmd)[-1]] = staged.is_file()

    monkeypatch.setattr(container_lifecycle, "run_captured", record)

    config = {
        "project_name": "proj",
        "deployed_services": ["qmd"],
        "images": {"site_ca": str(bundle)},
    }
    # `--dev` builds in a step of its own and starts with `--no-build`; a plain
    # detached start leaves the build to compose's implicit build-on-up. Each
    # shape twice: the second start is the one that used to find no CA.
    for dev_mode, building_step in ((True, "build"), (True, "build"), (False, "-d"), (False, "-d")):
        container_lifecycle._start_stack(
            config,
            ["build/services/docker-compose.0.yml"],
            repo,
            detached=True,
            dev_mode=dev_mode,
            env_path=repo / ".env",
        )
        assert seen.get(building_step) is True, f"`{building_step}` found no CA in its context"
        assert not staged.exists(), "the context kept the operator's CA after the deploy"
        seen.clear()


def test_a_deploy_clears_the_service_contexts_it_staged(tmp_path, monkeypatch):
    """End to end on the detached path: the copy compose read is gone when
    ``_start_stack`` returns."""
    repo = tmp_path / "repo"
    services = repo / "build" / "services"
    services.mkdir(parents=True)
    (repo / ".env").write_text("A=x\n", encoding="utf-8")
    (services / "docker-compose.0.yml").write_text(
        _service_compose("qmd", "./build/services/qmd", stages_ca=True), encoding="utf-8"
    )
    staged = _staged_ca(services / "qmd")

    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    monkeypatch.setattr(container_lifecycle, "_preflight_host_ports", lambda config, files: None)
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config: ["docker", "compose"]
    )
    monkeypatch.setattr(container_lifecycle, "log_endpoint_summary", lambda config, files: None)
    monkeypatch.setattr(
        container_lifecycle,
        "_build_project_image",
        lambda config, dev, env, ctx=None, compose_files=None: None,
    )
    scoped(
        monkeypatch,
        container_lifecycle,
        "subprocess",
        run=lambda cmd, *args, **kwargs: subprocess.CompletedProcess(
            list(cmd), 0, stdout="", stderr=""
        ),
    )
    # The dev build and the detached `up` both go through this one, which
    # spawns its own process rather than the patched `subprocess.run`.
    ran: list[list[str]] = []
    monkeypatch.setattr(
        container_lifecycle, "run_captured", lambda cmd, **kwargs: ran.append(list(cmd))
    )

    container_lifecycle._start_stack(
        {"project_name": "proj", "deployed_services": ["qmd"]},
        ["build/services/docker-compose.0.yml"],
        repo,
        detached=True,
        dev_mode=True,
        env_path=repo / ".env",
    )

    assert [cmd[-1] for cmd in ran][-2:] == ["build", "-d"], "the deploy did not build and start"
    assert not staged.exists()


def _attached_start(monkeypatch, repo, staged, **kwargs):
    """Drive ``_start_stack`` attached, recording the state AT the exec.

    Nothing of OSPREY runs after ``os.execvpe``, so a copy that is gone by
    the time ``_start_stack`` returns proves nothing: the stand-in below is
    the last moment a real start still exists.
    """
    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    monkeypatch.setattr(container_lifecycle, "_preflight_host_ports", lambda config, files: None)
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config: ["docker", "compose"]
    )
    monkeypatch.setattr(container_lifecycle, "log_endpoint_summary", lambda config, files: None)
    monkeypatch.setattr(
        container_lifecycle,
        "_build_project_image",
        lambda config, dev, env, ctx=None, compose_files=None: None,
    )
    scoped(
        monkeypatch,
        container_lifecycle,
        "subprocess",
        run=lambda cmd, *args, **kwargs: subprocess.CompletedProcess(
            list(cmd), 0, stdout="", stderr=""
        ),
    )
    ran: list[list[str]] = []
    monkeypatch.setattr(
        container_lifecycle, "run_captured", lambda cmd, **kwargs: ran.append(list(cmd))
    )
    execd: dict = {}
    monkeypatch.setattr(
        container_lifecycle.os,
        "execvpe",
        lambda file, args, env: execd.update(argv=list(args), staged=staged.exists()),
    )
    # An exec that lost its env would otherwise replace the test process
    # instead of failing an assertion.
    monkeypatch.setattr(
        container_lifecycle.os,
        "execvp",
        lambda *a: pytest.fail("an attached start must exec WITH its env"),
    )

    container_lifecycle._start_stack(
        {"project_name": "proj", "deployed_services": ["qmd"]},
        ["build/services/docker-compose.0.yml"],
        repo,
        detached=False,
        env_path=repo / ".env",
        **kwargs,
    )
    return ran, execd


def _staged_service_repo(tmp_path):
    """A rendered repo whose one service build context holds the staged CA."""
    repo = tmp_path / "repo"
    services = repo / "build" / "services"
    services.mkdir(parents=True)
    (repo / ".env").write_text("A=x\n", encoding="utf-8")
    (services / "docker-compose.0.yml").write_text(
        _service_compose("qmd", "./build/services/qmd", stages_ca=True), encoding="utf-8"
    )
    return repo, _staged_ca(services / "qmd")


def test_an_attached_deploy_clears_the_service_contexts_before_it_hands_over(tmp_path, monkeypatch):
    """End to end on the attached path: the copy compose read is gone at the
    moment the terminal is handed over, which is the last moment there is a
    process to clear it in."""
    repo, staged = _staged_service_repo(tmp_path)

    ran, execd = _attached_start(monkeypatch, repo, staged)

    joined = [" ".join(cmd) for cmd in ran]
    # The staged file is what the build reads, so the clear has to land after
    # the build and before the hand-off -- not instead of the build.
    assert any(cmd[-1] == "build" for cmd in ran), joined
    assert "up" in execd["argv"], execd
    assert "--no-build" in execd["argv"], execd
    assert execd["staged"] is False, execd


def test_an_attached_deploy_on_a_prebuilt_host_clears_them_too(tmp_path, monkeypatch):
    """The render stages the copy whether or not this host builds, so the clear
    is not conditional on a build having happened here."""
    monkeypatch.setenv("OSPREY_PREBUILT_IMAGES", "1")
    repo, staged = _staged_service_repo(tmp_path)

    ran, execd = _attached_start(monkeypatch, repo, staged)

    joined = [" ".join(cmd) for cmd in ran]
    assert not any(cmd[-1] == "build" for cmd in ran), joined
    assert execd["staged"] is False, execd


@pytest.mark.usefixtures("no_site_env")
def test_site_image_build_args_read_offline_from_the_top_level_key(tmp_path):
    """`offline: true` is what makes the image vendor its web assets — the same
    key `vendor.is_offline` reads at run time to decide whether to serve them."""
    args = container_lifecycle.site_image_build_args(
        {"project_name": "x", "offline": True}, tmp_path
    )
    assert _build_args(args) == {"OSPREY_OFFLINE": "1"}


@pytest.mark.usefixtures("no_site_env")
def test_site_image_build_args_omit_offline_when_the_key_is_off(tmp_path):
    args = container_lifecycle.site_image_build_args(
        {"project_name": "x", "offline": False}, tmp_path
    )
    assert "OSPREY_OFFLINE=1" not in args


def test_site_image_build_args_take_the_environment_ahead_of_the_config(monkeypatch, tmp_path):
    """Same precedence as the registry/tag axes: one shell can override a pin."""
    monkeypatch.delenv("OSPREY_SITE_CA", raising=False)
    monkeypatch.delenv("PIP_EXTRA_INDEX_URL", raising=False)
    monkeypatch.delenv("OSPREY_OFFLINE", raising=False)
    monkeypatch.delenv("OSPREY_BASE_REGISTRY", raising=False)
    monkeypatch.setenv("PIP_INDEX_URL", "https://from-the-shell.example.org/simple")
    monkeypatch.setenv("PIP_NO_PROXY", ".shell.example.org")

    config = {"project_name": "x", "images": {"pip_index_url": "https://pinned.example.org"}}
    args = container_lifecycle.site_image_build_args(config, tmp_path)

    assert _build_args(args) == {
        "PIP_INDEX_URL": "https://from-the-shell.example.org/simple",
        "PIP_NO_PROXY": ".shell.example.org",
    }


@pytest.mark.usefixtures("no_site_env")
def test_the_base_registry_takes_the_environment_ahead_of_the_config(monkeypatch, tmp_path):
    """One shell can point the base images at another mirror than the config pins."""
    monkeypatch.setenv("OSPREY_BASE_REGISTRY", "shell.example.org/hub")

    config = {"project_name": "x", "images": {"base_registry": "pinned.example.org/hub"}}
    args = container_lifecycle.site_image_build_args(config, tmp_path)

    assert _build_args(args) == {"OSPREY_BASE_REGISTRY": "shell.example.org/hub"}


@pytest.mark.usefixtures("no_site_env")
def test_project_image_build_cmd_carries_the_site_build_args(tmp_path):
    """The project image is one of the three managed builds fed by the helper."""
    cmd = container_lifecycle._project_image_build_cmd(
        _site_config(tmp_path, offline=True), "docker", str(tmp_path)
    )

    args = _build_args(cmd)
    assert args["OSPREY_SITE_CA"] == container_lifecycle.SITE_CA_CONTEXT_FILENAME
    assert args["PIP_INDEX_URL"] == "https://mirror.example.org/simple"
    assert args["OSPREY_OFFLINE"] == "1"
    # The context still comes last, behind every flag.
    assert cmd[-1] == str(tmp_path)


@pytest.mark.usefixtures("no_site_env")
def test_a_stated_image_platform_reaches_every_managed_build(tmp_path):
    """The project builder extends the one producer the sidecar does too, and a
    render's image is built FROM the project image rather than from a base of
    its own (#3322)."""
    from osprey.deployment.compose_generator import resolve_image_platform
    from osprey.deployment.web_terminals import render_images

    config = {"project_name": "myfacility", "images": {"platform": "linux/amd64"}}
    project = container_lifecycle._project_image_build_cmd(config, "docker", str(tmp_path))
    tier = render_images._render_image_build_cmd(
        "docker",
        str(tmp_path),
        "demo:local",
        "myfacility",
        "myfacility:local",
        resolve_image_platform(config),
    )

    assert container_lifecycle.site_image_build_args(config, tmp_path) == [
        "--platform",
        "linux/amd64",
    ]
    assert project[project.index("--platform") + 1] == "linux/amd64"
    assert tier[tier.index("--build-arg") + 1] == "OSPREY_DEPLOYMENT_IMAGE=myfacility:local"
    # The tier's FROM must find the deployment's image on the platform it was built for.
    assert tier[tier.index("--platform") + 1] == "linux/amd64"
    for cmd in (project, tier):
        assert cmd[-1] == str(tmp_path)


@pytest.mark.usefixtures("no_site_env")
def test_an_image_platform_no_builder_accepts_is_refused_before_the_build(tmp_path):
    config = {"project_name": "x", "images": {"platform": "linux/riscv64"}}

    with pytest.raises(ValueError, match="images.platform"):
        container_lifecycle.site_image_build_args(config, tmp_path)


# ---------------------------------------------------------------------------
# The project image build is watched, labeled with its own tag. A single-image
# build's BuildKit headers name no service (`#10 [ 2/13]`), so an unlabeled
# model parses the whole build into nothing -- silently, with no error. The
# assertion is therefore behavioural: feed the watcher a nameless header and
# require the row to come back under the image tag.
# ---------------------------------------------------------------------------


def test_build_project_image_watches_the_build_under_its_image_tag(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(container_lifecycle, "get_runtime_command", lambda config: ["docker"])
    calls = []
    monkeypatch.setattr(
        container_lifecycle,
        "run_captured",
        lambda cmd, **kwargs: calls.append(kwargs) or completed(),
    )
    config = {"project_name": "myfacility", "deployed_services": ["dispatch_worker"]}

    container_lifecycle._build_project_image(config, dev_mode=False, env={})

    (kwargs,) = calls
    watcher = kwargs["on_line"]
    assert watcher is not None, "the project image build runs unwatched"
    watcher("#10 [ 2/13] RUN pip install --no-cache-dir osprey-framework")
    (row,) = watcher.model.snapshot()
    assert row.service == "myfacility:local"
    assert row.step == "2/13"


# ---------------------------------------------------------------------------
# _build_project_image -- OSPREY_DEV is keyed on ACTUAL wheel-staging success
# (fail-closed). A --dev build whose wheel build/staging failed must NOT pass
# the pin-relaxing OSPREY_DEV=1 arg: with an unreleased pin that arg would
# silently install the latest published release instead of the local code the
# flag promises. The image is still built -- just with fail-loud pin semantics.
# ---------------------------------------------------------------------------


def _project_image_dev_build_cmds(monkeypatch, tmp_path, staging_result):
    """Run _build_project_image under --dev with a stubbed staging outcome;
    return the captured build argv list."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config: ["docker", "compose"]
    )
    monkeypatch.setattr(
        container_lifecycle,
        "_copy_local_framework_for_override",
        lambda project_root: staging_result,
    )
    calls = []
    # Stubbed at `run_captured`, not at `subprocess.run`: the build is watched
    # (`on_line=`), and a watched capture reads the child through a pipe rather
    # than writing it straight to the spool — so a `subprocess.run` stub would
    # be walked straight past and this test would launch a real `docker build`.
    monkeypatch.setattr(
        container_lifecycle,
        "run_captured",
        lambda cmd, **k: calls.append(cmd) or completed(),
    )
    config = {"project_name": "myfacility", "deployed_services": ["dispatch_worker"]}
    container_lifecycle._build_project_image(config, dev_mode=True, env={})
    return calls


def test_build_project_image_dev_passes_osprey_dev_when_wheel_staged(monkeypatch, tmp_path):
    (cmd,) = _project_image_dev_build_cmds(monkeypatch, tmp_path, staging_result=True)
    assert "OSPREY_DEV=1" in cmd
    assert cmd[cmd.index("OSPREY_DEV=1") - 1] == "--build-arg"


def test_build_project_image_dev_omits_osprey_dev_when_staging_fails(monkeypatch, tmp_path):
    (cmd,) = _project_image_dev_build_cmds(monkeypatch, tmp_path, staging_result=False)
    assert "OSPREY_DEV=1" not in cmd


def _fake_wheel_and_manifest_stage(project_root):
    """Staging stub that drops BOTH dev artifacts, like the real helper does."""
    Path(project_root, "osprey_framework-0.0.0-py3-none-any.whl").write_text("wheel")
    Path(project_root, "osprey-local-requirements.txt").write_text("softioc>=4.5\n")
    return True


def test_build_project_image_dev_cleans_staged_wheel_and_manifest(monkeypatch, tmp_path):
    """The finally-cleanup must remove BOTH staged artifacts — wheel AND
    osprey-local-requirements.txt — so neither poisons a later non-dev build."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(container_lifecycle, "get_runtime_command", lambda config: ["docker"])
    monkeypatch.setattr(
        container_lifecycle, "_copy_local_framework_for_override", _fake_wheel_and_manifest_stage
    )
    monkeypatch.setattr(container_lifecycle, "run_captured", lambda cmd, **k: completed())
    config = {"project_name": "myfacility", "deployed_services": ["dispatch_worker"]}

    container_lifecycle._build_project_image(config, dev_mode=True, env={})

    assert list(tmp_path.glob("*.whl")) == []
    assert not (tmp_path / "osprey-local-requirements.txt").exists()


def test_build_project_image_dev_cleans_staged_artifacts_on_build_failure(monkeypatch, tmp_path):
    """Cleanup runs in a finally: a failing image build must still remove the
    staged wheel + manifest."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(container_lifecycle, "get_runtime_command", lambda config: ["docker"])
    monkeypatch.setattr(
        container_lifecycle, "_copy_local_framework_for_override", _fake_wheel_and_manifest_stage
    )

    def _failing_build(cmd, **k):
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(container_lifecycle, "run_captured", _failing_build)
    config = {"project_name": "myfacility", "deployed_services": ["dispatch_worker"]}

    with pytest.raises(subprocess.CalledProcessError):
        container_lifecycle._build_project_image(config, dev_mode=True, env={})

    assert list(tmp_path.glob("*.whl")) == []
    assert not (tmp_path / "osprey-local-requirements.txt").exists()


# ---------------------------------------------------------------------------
# Endpoint summary wiring
#
# The summary only matters if _start_stack actually invokes it on every exit
# path, so the wiring itself is under test.
# ---------------------------------------------------------------------------


@pytest.fixture
def _wiring_calls(stubbed_start, monkeypatch, tmp_path):
    """Stub the start's collaborators; record the summary invocations."""
    calls: dict = {}

    monkeypatch.chdir(tmp_path)
    stubbed_start.config = {"deployed_services": ["event_dispatcher"]}
    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config: ["docker", "compose"]
    )
    scoped(monkeypatch, container_lifecycle, "subprocess", run=lambda *a, **k: completed())
    scoped(
        monkeypatch,
        "osprey.deployment.subprocess_capture",
        "subprocess",
        run=lambda *a, **k: completed(),
    )
    # Every deployment builds the project image, which agent-record runs on
    # and every render image is built FROM; that build has its own tests, and
    # these are about the compose argv.
    monkeypatch.setattr(container_lifecycle, "_build_project_image", lambda *a, **k: None)
    monkeypatch.setattr(
        container_lifecycle, "build_deployment_image", lambda *a, **k: "deployment:local"
    )
    monkeypatch.setattr(
        container_lifecycle,
        "log_endpoint_summary",
        lambda config, compose_files: calls.setdefault("summary", []).append(compose_files),
    )
    return calls


def test_start_prints_endpoint_summary_detached(stubbed_start, _wiring_calls):
    stubbed_start.start(detached=True)
    assert _wiring_calls["summary"] == [["docker-compose.yml"]]


def test_start_prints_endpoint_summary_on_web_path(stubbed_start, _wiring_calls, monkeypatch):
    stubbed_start.config = {"modules": {"web_terminals": _web_terminals_on()}}
    monkeypatch.setattr(container_lifecycle, "deploy_up_web_terminals", lambda *a, **k: None)
    monkeypatch.setattr(container_lifecycle, "preflight_web_terminals", lambda *a, **k: None)
    stubbed_start.start(detached=True)
    assert _wiring_calls["summary"] == [["docker-compose.yml"]]


def test_start_summarizes_even_when_nothing_deploys(stubbed_start, _wiring_calls):
    """The emptiest config: no services, no web tier. The early return must
    still emit the summary so 'web terminal (not configured)' is seen."""
    stubbed_start.config = {"deployed_services": []}
    stubbed_start.start(detached=True)
    assert _wiring_calls["summary"] == [["docker-compose.yml"]]


# ---------------------------------------------------------------------------
# _start_stack ordering: the web-terminal preflight (render check +
# .env.users credential gate) must run BEFORE the expensive project-image
# build -- a missing provider secret aborts in seconds, not after minutes of
# docker build.
# ---------------------------------------------------------------------------


def test_start_runs_web_terminal_preflight_before_image_build(stubbed_start, monkeypatch, tmp_path):
    order: list[str] = []

    web_config = {
        "deployed_services": [],
        "modules": {"web_terminals": {"enabled": True, "image_source": "local"}},
    }
    monkeypatch.chdir(tmp_path)
    stubbed_start.config = web_config
    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config=None: ["docker", "compose"]
    )
    monkeypatch.setattr(container_lifecycle, "_preflight_host_ports", lambda *a, **k: None)
    monkeypatch.setattr(container_lifecycle, "_ensure_service_tokens", lambda *a, **k: None)
    # The collect-all pass sits ahead of the preflight and probes the same
    # config; recorded rather than answered, so this test stays about ordering
    # and is not also asserting on the (empty) roster it declares.
    monkeypatch.setattr(
        container_lifecycle,
        "_collect_unmet_preconditions",
        lambda *a, **k: order.append("collect"),
    )
    monkeypatch.setattr(
        container_lifecycle,
        "preflight_web_terminals",
        lambda *a, **k: order.append("preflight"),
    )
    monkeypatch.setattr(
        container_lifecycle,
        "_build_project_image",
        lambda *a, **k: order.append("build_image"),
    )
    monkeypatch.setattr(
        container_lifecycle,
        "deploy_up_web_terminals",
        lambda *a, **k: order.append("web_up"),
    )
    monkeypatch.setattr(container_lifecycle, "log_endpoint_summary", lambda *a, **k: None)

    stubbed_start.start(detached=True)

    assert order == ["collect", "preflight", "build_image", "web_up"]


def test_start_no_web_terminals_skips_preflight(stubbed_start, monkeypatch, tmp_path):
    order: list[str] = []

    monkeypatch.chdir(tmp_path)
    stubbed_start.config = {"deployed_services": ["event_dispatcher"]}
    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config: ["docker", "compose"]
    )
    monkeypatch.setattr(container_lifecycle, "_preflight_host_ports", lambda *a, **k: None)
    monkeypatch.setattr(container_lifecycle, "_ensure_service_tokens", lambda *a, **k: None)
    monkeypatch.setattr(
        container_lifecycle,
        "preflight_web_terminals",
        lambda *a, **k: order.append("preflight"),
    )
    monkeypatch.setattr(
        container_lifecycle,
        "_build_project_image",
        lambda *a, **k: order.append("build_image"),
    )
    scoped(monkeypatch, container_lifecycle, "subprocess", run=lambda *a, **k: completed())
    scoped(
        monkeypatch,
        "osprey.deployment.subprocess_capture",
        "subprocess",
        run=lambda *a, **k: completed(),
    )
    monkeypatch.setattr(container_lifecycle, "log_endpoint_summary", lambda *a, **k: None)

    stubbed_start.start(detached=True)

    assert "preflight" not in order
    assert "build_image" in order


class TestResolvePipSpec:
    """The ``OSPREY_PIP_SPEC`` build arg must never name a nonexistent release.

    A hand-maintained version literal used to let this emit
    ``osprey-framework==<unreleased>``, which fails at pip resolve inside the
    image build with no indication of why.
    """

    def test_operator_override_wins(self, monkeypatch):
        monkeypatch.setenv("OSPREY_PIP_SPEC", "git+https://example.invalid/osprey@abc123")
        assert (
            container_lifecycle._resolve_pip_spec() == "git+https://example.invalid/osprey@abc123"
        )

    def test_release_pins_to_the_release(self, monkeypatch):
        monkeypatch.delenv("OSPREY_PIP_SPEC", raising=False)
        monkeypatch.setattr("osprey.version.is_release", lambda: True)
        monkeypatch.setattr("osprey.version.get_release_version", lambda: "2026.6.2")

        assert container_lifecycle._resolve_pip_spec() == "osprey-framework==2026.6.2"

    def test_development_build_refuses_and_names_the_way_out(self, monkeypatch):
        from osprey.deployment.errors import UnreleasedVersionPinError

        monkeypatch.delenv("OSPREY_PIP_SPEC", raising=False)
        monkeypatch.setattr("osprey.version.is_release", lambda: False)
        monkeypatch.setattr("osprey.version.get_release_version", lambda: "2026.6.2")
        monkeypatch.setattr(
            "osprey.version.get_running_version", lambda: "2026.6.2.post783+g83fda5e60"
        )

        with pytest.raises(UnreleasedVersionPinError) as excinfo:
            container_lifecycle._resolve_pip_spec()

        assert "783 commits past v2026.6.2" in excinfo.value.reason
        assert "--dev" in excinfo.value.remedy

    def test_override_still_wins_from_a_development_build(self, monkeypatch):
        """The escape hatch must not be gated behind being a release."""
        monkeypatch.setenv("OSPREY_PIP_SPEC", "osprey-framework==2026.6.2")
        monkeypatch.setattr("osprey.version.is_release", lambda: False)

        assert container_lifecycle._resolve_pip_spec() == "osprey-framework==2026.6.2"

    def test_dev_mode_does_not_refuse(self, monkeypatch):
        """``--dev`` is used *from* a development checkout — it must not refuse.

        The staged wheel is what the Dockerfile installs, so this spec is inert.
        Gating it here would block the workflow the refusal message recommends.
        """
        monkeypatch.delenv("OSPREY_PIP_SPEC", raising=False)
        monkeypatch.setattr("osprey.version.is_release", lambda: False)
        monkeypatch.setattr("osprey.version.get_release_version", lambda: "2026.6.2")

        assert container_lifecycle._resolve_pip_spec(dev_mode=True) == "osprey-framework==2026.6.2"

    def test_dev_run_whose_wheel_staging_failed_still_refuses(self, monkeypatch):
        """Callers pass the *effective* dev mode, which is False when staging failed.

        That build installs from PyPI after all, so it must not quietly ship
        released code in place of the checkout `--dev` was asked to test.
        """
        from osprey.deployment.errors import UnreleasedVersionPinError

        monkeypatch.delenv("OSPREY_PIP_SPEC", raising=False)
        monkeypatch.setattr("osprey.version.is_release", lambda: False)
        monkeypatch.setattr("osprey.version.get_release_version", lambda: "2026.6.2")
        monkeypatch.setattr(
            "osprey.version.get_running_version", lambda: "2026.6.2.post783+g83fda5e60"
        )

        with pytest.raises(UnreleasedVersionPinError):
            container_lifecycle._resolve_pip_spec(dev_mode=False)


class TestResolvePrebuiltImages:
    """Some deployment hosts cannot build images at all.

    No build tooling, no reachable registry, images side-loaded from a tarball
    instead. There a dev deploy's ``compose build`` is not slow but impossible,
    and the only thing that can run is an ``up`` against tags already present.

    The environment carries no switch unless a test below puts one there.
    """

    def test_the_default_is_to_build(self):
        assert container_lifecycle._resolve_prebuilt_images({}) is False

    @pytest.mark.parametrize("value", sorted(container_lifecycle._TRUTHY))
    def test_every_on_spelling_is_accepted(self, monkeypatch, value):
        """Operators reach for whichever word the rest of the framework took.

        A spelling that parsed as "off" would start a build on a host that
        cannot run one, and the failure would name compose rather than the
        variable that was misread.
        """
        monkeypatch.setenv("OSPREY_PREBUILT_IMAGES", value)
        assert container_lifecycle._resolve_prebuilt_images({}) is True

    @pytest.mark.parametrize("value", sorted(container_lifecycle._FALSY))
    def test_every_off_spelling_overrides_a_config_that_says_prebuilt(self, monkeypatch, value):
        """The env var wins in both directions, not just when it says "on".

        A one-way override would leave a config-pinned host unable to prove its
        build works again without an edit someone has to remember to revert.
        """
        monkeypatch.setenv("OSPREY_PREBUILT_IMAGES", value)
        assert container_lifecycle._resolve_prebuilt_images({"prebuilt_images": True}) is False

    @pytest.mark.parametrize("value", [" true ", "TRUE", "\tYes\n", "On"])
    def test_case_and_surrounding_whitespace_do_not_change_the_answer(self, monkeypatch, value):
        """A value pasted out of a shell script keeps its padding."""
        monkeypatch.setenv("OSPREY_PREBUILT_IMAGES", value)
        assert container_lifecycle._resolve_prebuilt_images({}) is True

    def test_the_config_key_turns_the_switch_on(self):
        assert container_lifecycle._resolve_prebuilt_images({"prebuilt_images": True}) is True

    def test_the_config_key_can_also_spell_out_the_default(self):
        assert container_lifecycle._resolve_prebuilt_images({"prebuilt_images": False}) is False

    def test_env_on_overrides_a_config_that_says_build(self, monkeypatch):
        monkeypatch.setenv("OSPREY_PREBUILT_IMAGES", "yes")
        assert container_lifecycle._resolve_prebuilt_images({"prebuilt_images": False}) is True

    @pytest.mark.parametrize("value", ["", "   ", "maybe", "2", "yes please"])
    def test_an_unreadable_value_defers_to_the_config(self, monkeypatch, value):
        """An empty or unrecognized export must not silently mean "off".

        Reading it as a decision would let a stray ``OSPREY_PREBUILT_IMAGES=``
        in an env file quietly re-enable building on a host whose config
        already said it cannot build.
        """
        monkeypatch.setenv("OSPREY_PREBUILT_IMAGES", value)
        assert container_lifecycle._resolve_prebuilt_images({"prebuilt_images": True}) is True
        assert container_lifecycle._resolve_prebuilt_images({}) is False


# ---------------------------------------------------------------------------
# The prebuilt-images switch at the two dev-mode build sites
# ---------------------------------------------------------------------------


def _dev_deploy_cmds(
    stubbed_start, monkeypatch, tmp_path, config_extra: dict | None = None, dev_mode: bool = True
) -> list[list[str]]:
    """Every argv a deploy runs down the plain (no web) path, ``--dev`` by default."""
    cmds: list[list[str]] = []
    config = {"deployed_services": ["event_dispatcher"], **(config_extra or {})}

    monkeypatch.chdir(tmp_path)
    stubbed_start.config = config
    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config: ["docker", "compose"]
    )
    # The project image is built by its own helper, outside the compose build
    # this switch gates; leaving it live would add argv that says nothing about
    # which branch ran.
    monkeypatch.setattr(container_lifecycle, "_build_project_image", lambda *a, **k: None)

    def _fake_run(cmd, env=None, check=False, **kwargs):  # noqa: ARG001 - subprocess.run's keywords
        cmds.append(list(cmd))
        return completed(returncode=0)

    scoped(monkeypatch, container_lifecycle, "subprocess", run=_fake_run)
    scoped(monkeypatch, "osprey.deployment.subprocess_capture", "subprocess", run=_fake_run)
    scoped(
        monkeypatch,
        "osprey.deployment.subprocess_capture",
        "subprocess",
        Popen=_fake_popen(lambda cmd, env: cmds.append(list(cmd))),
    )

    stubbed_start.start(detached=True, dev_mode=dev_mode)
    return cmds


def _compose_builds(cmds: list[list[str]]) -> list[list[str]]:
    return [cmd for cmd in cmds if cmd[-1] == "build" and _addresses(cmd, "docker-compose.yml")]


def test_a_dev_deploy_builds_the_service_images_by_default(stubbed_start, monkeypatch, tmp_path):
    """The baseline the switch has to leave alone."""

    cmds = _dev_deploy_cmds(stubbed_start, monkeypatch, tmp_path)

    assert len(_compose_builds(cmds)) == 1


def test_the_switch_removes_the_services_build_from_a_dev_deploy(
    stubbed_start, monkeypatch, tmp_path
):
    monkeypatch.setenv("OSPREY_PREBUILT_IMAGES", "1")

    cmds = _dev_deploy_cmds(stubbed_start, monkeypatch, tmp_path)

    assert _compose_builds(cmds) == []


def test_the_config_key_removes_it_too(stubbed_start, monkeypatch, tmp_path):
    cmds = _dev_deploy_cmds(stubbed_start, monkeypatch, tmp_path, {"prebuilt_images": True})

    assert _compose_builds(cmds) == []


def test_env_off_restores_the_build_a_prebuilt_config_would_have_skipped(
    stubbed_start, monkeypatch, tmp_path
):
    monkeypatch.setenv("OSPREY_PREBUILT_IMAGES", "false")

    cmds = _dev_deploy_cmds(stubbed_start, monkeypatch, tmp_path, {"prebuilt_images": True})

    assert len(_compose_builds(cmds)) == 1


def test_the_up_still_carries_no_build_when_the_build_was_skipped(
    stubbed_start, monkeypatch, tmp_path
):
    """``up --no-build`` is what makes the skip safe on a host that cannot build.

    Without it compose would build on ``up`` instead, moving the failure rather
    than removing it.
    """
    monkeypatch.setenv("OSPREY_PREBUILT_IMAGES", "1")

    cmds = _dev_deploy_cmds(stubbed_start, monkeypatch, tmp_path)

    up = next(cmd for cmd in cmds if "up" in cmd)
    assert "--no-build" in up
    assert "--build" not in up


def test_the_web_terminals_path_skips_its_services_build_too(
    stubbed_start, captured_combined_runs, monkeypatch
):
    """A web-terminals deploy builds the backend services on its own path.

    That second build site is the one a web-terminals host actually hits, so a
    switch wired only into the plain path would look correct in tests and still
    fail the deployment it was written for.
    """
    steps: list[str] = []
    monkeypatch.setattr(provision, "_report_step", steps.append)
    monkeypatch.setenv("OSPREY_PREBUILT_IMAGES", "1")

    stubbed_start.start(detached=False, dev_mode=True)

    cmds = [c["cmd"] for c in captured_combined_runs["calls"]]
    assert _compose_builds(cmds) == []
    assert "skipped image build (prebuilt images)" in steps
    assert "built service images" not in steps


def test_the_web_terminals_path_builds_when_the_switch_is_off(
    stubbed_start, captured_combined_runs, monkeypatch
):
    steps: list[str] = []
    monkeypatch.setattr(provision, "_report_step", steps.append)
    monkeypatch.setenv("OSPREY_PREBUILT_IMAGES", "off")

    stubbed_start.start(detached=False, dev_mode=True)

    cmds = [c["cmd"] for c in captured_combined_runs["calls"]]
    assert len(_compose_builds(cmds)) == 1
    assert "built service images" in steps
    assert "skipped image build (prebuilt images)" not in steps


def test_a_non_dev_up_omits_no_build_unless_the_images_are_prebuilt(
    stubbed_start, monkeypatch, tmp_path
):
    """The baseline the non-dev half of the switch has to leave alone.

    A non-dev deploy has no build step of its own, and a build-only service
    with no published upstream tag reaches its image solely through compose's
    implicit build-on-up. Suppressing that unconditionally would break every
    ordinary deploy.
    """

    cmds = _dev_deploy_cmds(stubbed_start, monkeypatch, tmp_path, dev_mode=False)

    up = next(cmd for cmd in cmds if "up" in cmd)
    assert "--no-build" not in up


def test_the_switch_adds_no_build_to_a_non_dev_up(stubbed_start, monkeypatch, tmp_path):
    """A pull-only mirror deploy must fail on a missing image, not build one.

    Non-dev keeps no build step to skip, so compose's implicit build-on-up is
    the whole of what the switch has to suppress here: without ``--no-build``
    a tag the mirror never delivered would be answered by a locally-tagged
    impostor built from the template's ``build:`` block.
    """
    monkeypatch.setenv("OSPREY_PREBUILT_IMAGES", "1")

    cmds = _dev_deploy_cmds(stubbed_start, monkeypatch, tmp_path, dev_mode=False)

    up = next(cmd for cmd in cmds if "up" in cmd)
    assert "--no-build" in up
    assert "--build" not in up


def test_the_config_key_adds_no_build_to_a_non_dev_up_too(stubbed_start, monkeypatch, tmp_path):
    cmds = _dev_deploy_cmds(
        stubbed_start, monkeypatch, tmp_path, {"prebuilt_images": True}, dev_mode=False
    )

    up = next(cmd for cmd in cmds if "up" in cmd)
    assert "--no-build" in up


def test_env_off_restores_the_implicit_build_a_prebuilt_config_would_have_suppressed(
    stubbed_start, monkeypatch, tmp_path
):
    monkeypatch.setenv("OSPREY_PREBUILT_IMAGES", "false")

    cmds = _dev_deploy_cmds(
        stubbed_start, monkeypatch, tmp_path, {"prebuilt_images": True}, dev_mode=False
    )

    up = next(cmd for cmd in cmds if "up" in cmd)
    assert "--no-build" not in up


def test_the_web_terminals_services_up_gets_no_build_in_non_dev_too(
    stubbed_start, captured_combined_runs, monkeypatch
):
    """The second implicit-build site, wired for the same reason as the first.

    A web-terminals host reaches its backend services through this invocation
    and never through the plain path, so a switch wired only there would look
    correct in tests and still build an impostor on the deployment it was
    written for. The web-terminal stack's own ``up`` is untouched: its images
    are registry-hosted and it has no ``build:`` block to suppress.
    """
    steps: list[str] = []
    monkeypatch.setattr(provision, "_report_step", steps.append)
    monkeypatch.setenv("OSPREY_PREBUILT_IMAGES", "1")

    stubbed_start.start(detached=False)

    cmds = [c["cmd"] for c in captured_combined_runs["calls"] if "up" in c["cmd"]]
    services_up = next(c for c in cmds if _addresses(c, "docker-compose.yml"))
    web_up = next(c for c in cmds if _addresses(c, "docker-compose.web.yml"))
    assert "--no-build" in services_up
    assert "--no-build" not in web_up
    # Non-dev has no build step to report skipping — that line stays dev-only.
    assert "skipped image build (prebuilt images)" not in steps


def test_the_web_terminals_services_up_omits_no_build_when_prebuilt_is_off(
    stubbed_start, captured_combined_runs, monkeypatch
):
    monkeypatch.setenv("OSPREY_PREBUILT_IMAGES", "off")

    stubbed_start.start(detached=False)

    cmds = [c["cmd"] for c in captured_combined_runs["calls"] if "up" in c["cmd"]]
    services_up = next(c for c in cmds if _addresses(c, "docker-compose.yml"))
    assert "--no-build" not in services_up


# ---------------------------------------------------------------------------
# The prebuilt-images switch at the PROJECT image build
# ---------------------------------------------------------------------------
# The dispatch worker's image has no compose `build:` block, so it is built by
# `_build_project_image` — a `<runtime> build` of this repo, outside every
# compose invocation the switch was originally wired into. A prebuilt host runs
# that build with no build tooling; worse, under an `images.registry` the tag it
# builds is the registry-qualified one, so a host that PULLED the worker image
# would have it overwritten by a local rebuild wearing the same name.

_WORKER_CONFIG = {"project_name": "myfacility", "deployed_services": ["dispatch_worker"]}
_MIRRORED_WORKER_CONFIG = {
    "project_name": "myfacility",
    "deployed_services": ["dispatch_worker"],
    "images": {"registry": "registry.example.org/physics", "tag": "2026.6.2"},
}


def _project_image_build_calls(monkeypatch, tmp_path, config, *, dev_mode=False):
    """Every argv ``_build_project_image`` runs, plus the steps it reported."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(container_lifecycle, "get_runtime_command", lambda config: ["docker"])
    cmds: list[list[str]] = []
    monkeypatch.setattr(
        container_lifecycle,
        "run_captured",
        lambda cmd, **kwargs: cmds.append(list(cmd)) or completed(),
    )
    steps: list[str] = []
    monkeypatch.setattr(container_lifecycle, "_report_step", steps.append)
    monkeypatch.setattr(container_lifecycle, "_report_group", lambda name: None)

    container_lifecycle._build_project_image(config, dev_mode=dev_mode, env={})
    return cmds, steps


def test_the_project_image_is_built_when_the_switch_is_off(monkeypatch, tmp_path):
    """The baseline the switch has to leave alone."""

    cmds, _steps = _project_image_build_calls(monkeypatch, tmp_path, _WORKER_CONFIG)

    assert len(cmds) == 1 and cmds[0][:2] == ["docker", "build"]


def test_the_switch_removes_the_project_image_build(monkeypatch, tmp_path):
    """A host that cannot build must not be handed a `docker build` anyway."""
    monkeypatch.setenv("OSPREY_PREBUILT_IMAGES", "1")

    cmds, steps = _project_image_build_calls(monkeypatch, tmp_path, _WORKER_CONFIG)

    assert cmds == []
    assert "skipped image build (prebuilt images)" in steps


def test_the_config_key_removes_the_project_image_build_too(monkeypatch, tmp_path):
    """The switch is a property of the deployment as well as of the shell."""

    cmds, steps = _project_image_build_calls(
        monkeypatch, tmp_path, {**_WORKER_CONFIG, "prebuilt_images": True}
    )

    assert cmds == []
    assert "skipped image build (prebuilt images)" in steps


def test_a_pulled_registry_image_is_never_rebuilt_over(monkeypatch, tmp_path):
    """The failure the switch prevents on a host that CAN build.

    With an ``images.registry`` axis the project image's tag is the registry
    reference the deploy pulled. Building it locally does not merely waste
    minutes — it replaces the published image with a locally assembled one
    carrying the same name, and nothing downstream can tell the two apart.
    """
    monkeypatch.setenv("OSPREY_PREBUILT_IMAGES", "yes")

    cmds, _steps = _project_image_build_calls(monkeypatch, tmp_path, _MIRRORED_WORKER_CONFIG)

    assert cmds == []


def test_env_off_restores_the_project_image_build_a_prebuilt_config_would_have_skipped(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("OSPREY_PREBUILT_IMAGES", "false")

    cmds, _steps = _project_image_build_calls(
        monkeypatch, tmp_path, {**_WORKER_CONFIG, "prebuilt_images": True}
    )

    assert len(cmds) == 1


def test_a_dev_run_on_a_prebuilt_host_builds_no_project_image_either(monkeypatch, tmp_path):
    """``--dev`` is the mode that stages a wheel and builds — and the one a
    build-tool-less host cannot run at all."""
    monkeypatch.setenv("OSPREY_PREBUILT_IMAGES", "1")

    cmds, _steps = _project_image_build_calls(monkeypatch, tmp_path, _WORKER_CONFIG, dev_mode=True)

    assert cmds == []


def test_the_skip_line_is_only_reported_where_a_build_was_actually_taken_away(
    monkeypatch, tmp_path
):
    """A deployment with nothing on the project image had no build to skip.

    agent-record runs on the project image in every deployment, so only its
    pin to another image leaves nothing there.
    """
    monkeypatch.setenv("OSPREY_PREBUILT_IMAGES", "1")

    cmds, steps = _project_image_build_calls(
        monkeypatch,
        tmp_path,
        {
            "project_name": "myfacility",
            "deployed_services": ["mongodb"],
            "services": {"agent_record": {"image": "registry.example.org/record:1"}},
        },
    )

    assert cmds == []
    assert steps == []


@pytest.mark.parametrize("service", container_lifecycle._PROJECT_IMAGE_SERVICES)
def test_every_project_image_service_builds_the_project_image_on_its_own(
    monkeypatch, tmp_path, service
):
    """Each service on the project image is enough, alone, to build it."""

    cmds, _steps = _project_image_build_calls(
        monkeypatch, tmp_path, {"project_name": "myfacility", "deployed_services": [service]}
    )

    assert len(cmds) == 1
    (cmd,) = cmds
    assert cmd[:2] == ["docker", "build"]
    assert cmd[cmd.index("-t") + 1] == "myfacility:local"


def test_a_dev_run_builds_the_project_image_for_an_archive_without_the_worker(
    monkeypatch, tmp_path
):
    """The ``osprey up -d --dev`` shape of a deployment with the archive and no worker."""
    monkeypatch.setattr(
        container_lifecycle, "_copy_local_framework_for_override", lambda project_root: True
    )
    monkeypatch.setattr(container_lifecycle, "_staged_dev_artifact_paths", lambda root: set())

    cmds, _steps = _project_image_build_calls(
        monkeypatch,
        tmp_path,
        {"project_name": "myfacility", "deployed_services": ["archive"]},
        dev_mode=True,
    )

    assert len(cmds) == 1
    (cmd,) = cmds
    assert "OSPREY_DEV=1" in cmd
    assert cmd[cmd.index("OSPREY_DEV=1") - 1] == "--build-arg"


def test_a_pinned_archive_image_builds_nothing(monkeypatch, tmp_path):
    """An archive pinned to another image, or an env override, needs no project build.

    Pinned beside the always-deployed agent-record, which would otherwise build
    the project image for itself.
    """
    pinned = {
        "project_name": "myfacility",
        "deployed_services": ["archive"],
        "services": {
            "archive": {"image": "registry.example.org/x:1"},
            "agent_record": {"image": "registry.example.org/record:1"},
        },
    }

    cmds, _steps = _project_image_build_calls(monkeypatch, tmp_path, pinned)

    assert cmds == []
    unpinned = {"project_name": "myfacility", "deployed_services": ["archive"]}
    assert (
        container_lifecycle._project_image_build_target(
            unpinned, {"OSPREY_WORKER_IMAGE": "prebuilt:1"}
        )
        is None
    )


def test_a_pinned_worker_still_builds_for_an_archive_on_the_project_image():
    """A worker on another image does not take the build away from the archive."""
    config = {
        "project_name": "myfacility",
        "deployed_services": ["dispatch_worker", "archive"],
        "services": {"dispatch_worker": {"image": "registry.example.org/worker:1"}},
    }

    assert container_lifecycle._project_image_build_target(config, {}) == "myfacility:local"


def test_a_prebuilt_host_reports_the_skip_for_an_archive_only_deployment(monkeypatch, tmp_path):
    """The prebuilt switch took a build away from the archive, so the skip is reported."""
    monkeypatch.setenv("OSPREY_PREBUILT_IMAGES", "1")

    cmds, steps = _project_image_build_calls(
        monkeypatch, tmp_path, {"project_name": "myfacility", "deployed_services": ["archive"]}
    )

    assert cmds == []
    assert "skipped image build (prebuilt images)" in steps


def test_every_template_on_the_project_image_is_a_project_image_service():
    """A service template that falls back to the project image joins the build gate."""
    import osprey.templates

    services_root = Path(osprey.templates.__file__).parent / "services"
    on_project_image = {
        template.parent.name
        for template in services_root.glob("*/docker-compose.yml.j2")
        if "default(osprey_images.worker)" in template.read_text(encoding="utf-8")
    }

    # The history page is derived from the config rather than deployed by name,
    # so it joins the gate through its predicate (test_history_service.py);
    # agent-record is derived and always deployed, so it joins unconditionally;
    # a projected application runtime joins by its row (_projected_services).
    assert on_project_image == {
        *container_lifecycle._PROJECT_IMAGE_SERVICES,
        HISTORY_SERVICE,
        container_lifecycle.AGENT_RECORD_TEMPLATE_DIR,
        "app_runtime",
    }


def test_the_switch_answers_the_build_target_question_too(monkeypatch):
    """`_project_image_build_target` is what the preflight probe reads.

    It reports the unreleased-pin refusal as a DEFINITE one — a fact about a
    build that is going to happen. On a prebuilt host no build happens, so a
    refusal there would send the operator to fix something that never runs.
    """
    monkeypatch.delenv("OSPREY_PIP_SPEC", raising=False)
    monkeypatch.setattr("osprey.version.is_release", lambda: False)
    monkeypatch.setattr("osprey.version.get_release_version", lambda: "2026.6.2")
    monkeypatch.setattr("osprey.version.get_running_version", lambda: "2026.6.2.post783+g83fda5e60")

    assert container_lifecycle._project_image_build_target(_WORKER_CONFIG, {}) is not None
    assert container_lifecycle._unreleased_pin_problem(_WORKER_CONFIG, {}, dev_mode=False)

    monkeypatch.setenv("OSPREY_PREBUILT_IMAGES", "1")
    assert container_lifecycle._project_image_build_target(_WORKER_CONFIG, {}) is None
    assert container_lifecycle._unreleased_pin_problem(_WORKER_CONFIG, {}, dev_mode=False) is None


# ---------------------------------------------------------------------------
# Staged archiver bring-up
# ---------------------------------------------------------------------------


class _FakeAdmin:
    """``client.admin``, answering ``ping`` only after ``fail_times`` refusals."""

    def __init__(self, fail_times: int = 0):
        self.fail_times = fail_times
        self.pings = 0

    def command(self, _name):
        self.pings += 1
        if self.fail_times > 0:
            self.fail_times -= 1
            from pymongo.errors import ServerSelectionTimeoutError

            raise ServerSelectionTimeoutError("store not up yet")
        return {"ok": 1}


class _FakeCollection:
    """Just enough of a pymongo collection for the staged bring-up's own calls."""

    def __init__(self, fail_pings: int = 0, name: str = "pv_history", timeline=None):
        self.admin = _FakeAdmin(fail_pings)
        self.name = name
        self.dropped = False
        # Shared with the compose fake, so a drop is ordered against the quiesce.
        self.timeline = timeline if timeline is not None else []
        # collection.database.client.admin is the path the health poll walks,
        # and the path the archive job checks the store on before it writes.
        self.database = type("_Db", (), {"client": type("_Client", (), {"admin": self.admin})()})()

    def drop(self):
        self.dropped = True
        self.timeline.append(f"drop {self.name}")


ARCHIVER_CONFIG = {
    "deployed_services": ["mongodb", "archiver_recorder", "virtual_accelerator"],
    "services": {"mongodb": {"compression": "zstd", "port_host": 27017}},
    "va_archiver": {
        "retention_days": 1,
        "hot_span_hours": 1,
        "hot_cadence_sec": 10,
        "tail_cadence_sec": 60,
    },
    "archiver": {
        "mongodb_archiver": {
            "host": "localhost",
            "port": 27017,
            "name": "osprey_archiver",
            "collection": "pv_history",
            "auth": {
                "source": "admin",
                "username": "osprey",
                "password_env": "MONGO_ROOT_PASSWORD",
            },
            "timeout_s": 5,
        }
    },
}


@pytest.fixture
def staged_archiver(stubbed_start, monkeypatch, tmp_path):
    """Drive ``_start_stack`` for an archiver project with every store call faked.

    Records the compose argv in order (so the *sequence* of staged store, quiesce
    and full bring-up is assertable) plus what the seeder was asked to do.
    """
    from osprey.simulation import apply as apply_mod
    from osprey_connectors.simulation import archive

    timeline: list[str] = []
    state: dict = {
        "cmds": [],
        # Every compose verb, drop and seed in the order they happened.
        "timeline": timeline,
        "collection": _FakeCollection(timeline=timeline),
        # Any other collection the deploy opens, by name.
        "collections": {},
        "seeded": [],
        "reapplied": [],
        "fingerprint_state": archive.SeedState.ABSENT,
        "differences": (),
        "returncode": 0,
    }

    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("MONGO_ROOT_PASSWORD=s3cret\n")

    stubbed_start.config = dict(ARCHIVER_CONFIG)
    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config: ["docker", "compose"]
    )
    monkeypatch.setattr(container_lifecycle, "_ensure_service_tokens", lambda *a, **k: None)
    monkeypatch.setattr(container_lifecycle, "_build_project_image", lambda *a, **k: None)
    monkeypatch.setattr(container_lifecycle, "log_endpoint_summary", lambda *a, **k: None)

    def _fake_run(cmd, env=None, check=False, **kwargs):  # noqa: ARG001 - subprocess.run's keywords
        state["cmds"].append(list(cmd))
        state["timeline"].extend(_verbs([cmd]))
        # A real CompletedProcess, because the quiesce checks its returncode.
        # `returncode` models the *quiesce* specifically: every other compose
        # call runs under check=True, so a blanket non-zero would abort the
        # deploy before the behaviour under test is reached.
        rc = state["returncode"] if "stop" in cmd else 0
        return subprocess.CompletedProcess(list(cmd), rc)

    scoped(monkeypatch, container_lifecycle, "subprocess", run=_fake_run)
    scoped(monkeypatch, "osprey.deployment.subprocess_capture", "subprocess", run=_fake_run)

    # The seed's input is the archive composite of the render's simulator view,
    # exercised by its own module's tests; it does not belong in an argv test.
    # The archive job that seeds from it runs in process here, so the drop and
    # the seed it performs are ordered against the compose verbs of the start.
    state["jobs"] = deploy_archive_jobs_in_process(
        monkeypatch, addresses=["SR:BPM1:X"], timeline=timeline
    )
    monkeypatch.setattr(
        container_lifecycle,
        "_reapply_active_scenarios",
        lambda config, project_dir, archive_job: state["reapplied"].append(project_dir),
    )

    @contextmanager
    def _fake_collection(store):
        name = store["collection"]
        if name == state["collection"].name:
            state["store"] = store
            yield state["collection"]
            return
        state.setdefault("opened_stores", []).append(store)
        yield state["collections"].setdefault(
            name, _FakeCollection(name=name, timeline=state["timeline"])
        )

    monkeypatch.setattr(apply_mod, "archiver_collection", _fake_collection)
    monkeypatch.setattr(
        archive,
        "compare_fingerprint",
        lambda collection, fingerprint: archive.FingerprintComparison(
            state["fingerprint_state"], state["differences"]
        ),
    )

    def _fake_seed_base(
        collection,  # noqa: ARG001 - seed_base's collection handle, the rest in **kwargs
        seeded,
        knobs,
        **kwargs,
    ):
        channels = list(seeded.addresses)
        state["timeline"].append("seed")
        state["seeded"].append({"channels": channels, "knobs": knobs, "kwargs": kwargs})
        # The staged step reports on what it wrote, so hand back a real report.
        return archive.SeedReport(documents=10, channels=len(channels))

    monkeypatch.setattr(archive, "seed_base", _fake_seed_base)
    return state


def _verbs(cmds):
    """The compose verb (plus service argument) of each recorded invocation.

    Strips the runtime command and the leading option pairs — the invocation
    contract's ``--project-directory``, plus ``-f``, ``--env-file`` and
    ``--progress`` — which are the same on every invocation and only obscure
    the ordering under test.
    """
    verbs = []
    for cmd in cmds:
        rest = list(cmd)
        while rest and rest[0] in ("docker", "compose", "podman"):
            rest.pop(0)
        while rest and rest[0] in ("-f", "--env-file", "--progress", "--project-directory"):
            del rest[:2]
        verbs.append(" ".join(rest))
    return verbs


def test_staged_store_comes_up_before_the_full_bring_up(stubbed_start, staged_archiver):
    """The store is started alone first: the recorder must never race the seeder
    into creating the collection with the wrong indexes."""
    stubbed_start.start(detached=True)

    verbs = _verbs(staged_archiver["cmds"])
    staged = verbs.index("up -d mongodb")
    full = verbs.index("up --remove-orphans -d")
    assert staged < full


def test_reseed_quiesces_the_recorder_before_dropping_the_collection(
    stubbed_start, staged_archiver
):
    """The recorder writes into the collection being dropped, so it is stopped
    first. The following `up` restores it — nothing here has to undo the stop."""
    stubbed_start.start(detached=True)

    verbs = _verbs(staged_archiver["cmds"])
    assert verbs.index("stop archiver-recorder") < verbs.index("up --remove-orphans -d")
    assert staged_archiver["collection"].dropped
    assert len(staged_archiver["seeded"]) == 1


@pytest.mark.parametrize("state", ["ABSENT", "MISMATCH"])
def test_reseed_drops_both_collections_while_the_recorder_is_quiesced(
    stubbed_start, staged_archiver, state
):
    """The recorder writes traces into the waveform sibling too, so it is dropped
    with the snapshot collection, after the quiesce and before the seed and the
    bring-up that restarts the recorder."""
    from osprey_connectors.simulation.archive import SeedState, waveform_collection

    staged_archiver["fingerprint_state"] = getattr(SeedState, state)
    stubbed_start.start(detached=True)

    timeline = staged_archiver["timeline"]
    waveforms = waveform_collection("pv_history")
    stop = timeline.index("stop archiver-recorder")
    drop_scalar = timeline.index("drop pv_history")
    drop_waveforms = timeline.index(f"drop {waveforms}")
    seed = timeline.index("seed")
    restart = timeline.index("up --remove-orphans -d")
    assert stop < drop_scalar < seed
    assert stop < drop_waveforms < seed
    assert seed < restart
    assert staged_archiver["collections"][waveforms].dropped


def test_the_waveform_drop_opens_the_same_store(stubbed_start, staged_archiver):
    """Same server, credentials and database — only the collection differs."""
    from osprey_connectors.simulation.archive import waveform_collection

    stubbed_start.start(detached=True)

    (opened,) = staged_archiver["opened_stores"]
    assert opened == {
        **staged_archiver["store"],
        "collection": waveform_collection(staged_archiver["store"]["collection"]),
    }


def test_matching_fingerprint_keeps_the_waveform_history(stubbed_start, staged_archiver):
    from osprey_connectors.simulation.archive import SeedState

    staged_archiver["fingerprint_state"] = SeedState.MATCH
    stubbed_start.start(detached=True)

    assert not any(event.startswith("drop") for event in staged_archiver["timeline"])
    assert staged_archiver["collections"] == {}


def test_absent_fingerprint_seeds_after_a_volume_wipe(stubbed_start, staged_archiver, tmp_path):
    """`clean`/`rebuild` remove the volume, leaving no manifest — the same path a
    first deploy takes, which is what makes a wiped store re-seed."""
    stubbed_start.start(detached=True)

    assert len(staged_archiver["seeded"]) == 1
    assert staged_archiver["reapplied"] == [tmp_path]


def test_the_seed_is_requested_of_the_archive_job_with_what_the_start_resolved(
    stubbed_start, staged_archiver
):
    """The start decides and the job works: one base-seed request, carrying the
    knobs and compressor the start fingerprinted and the scenario state it read."""
    from datetime import UTC, datetime

    before = datetime.now(UTC).timestamp()
    stubbed_start.start(detached=True)

    (job,) = staged_archiver["jobs"]
    (request,) = job.requests
    assert request["op"] == "seed-base"
    # The size rule of the archive's waveforms travels with the grid's knobs,
    # at its defaults where the config states none.
    assert request["knobs"] == {
        **ARCHIVER_CONFIG["va_archiver"],
        "waveform_max_elements": 500_000,
        "waveform_oversize": "omit",
        "waveform_reduced_elements": None,
        "waveform_reduced_cadence_sec": None,
        "waveform_reduce_images": False,
    }
    assert request["compression"] == "zstd"
    assert (request["names"], request["applied_at_s"]) == ([], None)
    assert before <= request["t0_s"] <= datetime.now(UTC).timestamp()


def test_the_jobs_image_is_resolved_before_the_recorder_is_stopped_for_it(
    stubbed_start, staged_archiver
):
    """A first start builds the image the job runs. A build that fails must find
    the recorder still writing and both collections still there."""
    stubbed_start.start(detached=True)

    timeline = staged_archiver["timeline"]
    image = timeline.index("archive job image")
    assert timeline.index("up -d mongodb") < image
    assert image < timeline.index("stop archiver-recorder") < timeline.index("drop pv_history")


def test_a_matching_store_starts_no_archive_job(stubbed_start, staged_archiver):
    from osprey_connectors.simulation.archive import SeedState

    staged_archiver["fingerprint_state"] = SeedState.MATCH
    stubbed_start.start(detached=True)

    assert [job.requests for job in staged_archiver["jobs"]] == [[]]
    assert "archive job image" not in staged_archiver["timeline"]


def test_a_failed_seed_job_stops_the_start_in_the_jobs_words(
    stubbed_start, staged_archiver, monkeypatch
):
    """A model that cannot be solved in the image is the deployment's fault to
    report, in the engine's own words, before the rest of the stack starts."""
    from osprey.simulation import archive_job

    def _engine_error(*args, **kwargs):
        raise RuntimeError("GATE_A: the engine could not track the line")

    monkeypatch.setattr(archive_job, "open_archive", _engine_error)

    with pytest.raises(RuntimeError, match="GATE_A: the engine could not track the line"):
        stubbed_start.start(detached=True)

    assert "up --remove-orphans -d" not in _verbs(staged_archiver["cmds"])
    assert not staged_archiver["collection"].dropped


def test_a_store_whose_render_holds_no_archive_job_is_refused_with_the_remedy(
    stubbed_start, staged_archiver, monkeypatch
):
    """No job in the render, no way to the model's image: the start names the
    rebuild rather than solving the model in its own process."""
    monkeypatch.setattr(container_lifecycle, "_deploy_archive_job", lambda *a, **k: None)

    with pytest.raises(RuntimeError, match="holds no archive job") as caught:
        stubbed_start.start(detached=True)

    assert "`osprey build`" in str(caught.value)
    assert "up -d mongodb" not in _verbs(staged_archiver["cmds"])
    assert staged_archiver["seeded"] == []


def test_matching_fingerprint_skips_the_seed(stubbed_start, staged_archiver):
    """Unchanged knobs mean the stored archive already describes this profile:
    nothing is dropped, written, or re-applied, and the recorder keeps running."""
    from osprey_connectors.simulation.archive import SeedState

    staged_archiver["fingerprint_state"] = SeedState.MATCH
    stubbed_start.start(detached=True)

    verbs = _verbs(staged_archiver["cmds"])
    assert "up -d mongodb" in verbs
    assert "stop archiver-recorder" not in verbs
    assert staged_archiver["seeded"] == []
    assert staged_archiver["reapplied"] == []
    assert not staged_archiver["collection"].dropped


def test_mismatched_fingerprint_rebuilds_and_reapplies(stubbed_start, staged_archiver, tmp_path):
    """Changed knobs make the stored coverage wrong, so the base is rebuilt and
    the active scenario set re-applied onto it — otherwise the deployment would
    claim a fault whose history it had just erased."""
    from osprey_connectors.simulation.archive import SeedState

    staged_archiver["fingerprint_state"] = SeedState.MISMATCH
    staged_archiver["differences"] = (("retention_days", 30, 1),)
    stubbed_start.start(detached=True)

    assert staged_archiver["collection"].dropped
    assert len(staged_archiver["seeded"]) == 1
    assert staged_archiver["reapplied"] == [tmp_path]


@pytest.mark.parametrize("state", ["ABSENT", "MISMATCH"])
def test_drop_and_rebuild_always_implies_a_quiesced_recorder(stubbed_start, staged_archiver, state):
    """The invariant, stated once for every path that reaches it: a rebuild of
    the base implies a quiesced recorder.

    Not "mismatch quiesces and absent does not" — that conditional would leave
    the absent path letting a writer run into a collection being dropped
    underneath it. Stopping a service that was never started is a no-op, so the
    unconditional rule is both simpler and strictly safer.
    """
    from osprey_connectors.simulation.archive import SeedState

    staged_archiver["fingerprint_state"] = getattr(SeedState, state)
    stubbed_start.start(detached=True)

    verbs = _verbs(staged_archiver["cmds"])
    assert "stop archiver-recorder" in verbs
    assert staged_archiver["collection"].dropped


@pytest.mark.parametrize(
    ("state", "expect_seed"),
    [("MISMATCH", False), ("ABSENT", True)],
)
def test_keep_archiver_base_suppresses_only_the_mismatch_rebuild(
    stubbed_start, staged_archiver, state, expect_seed
):
    """The flag keeps an EXISTING base; it does not mean "never seed".

    On a mismatch it preserves recorded history at the cost of honesty about the
    new knobs. On an absent manifest — a first deploy, or a wiped volume — there
    is no base to keep, so the seed must still happen; otherwise the flag would
    silently leave the deployment with no history at all. This is also why
    `rebuild` needs no flag of its own: it always lands on the absent path.
    """
    from osprey_connectors.simulation.archive import SeedState

    staged_archiver["fingerprint_state"] = getattr(SeedState, state)
    staged_archiver["differences"] = (("retention_days", 30, 1),)
    stubbed_start.start(detached=True, keep_archiver_base=True)

    assert bool(staged_archiver["seeded"]) is expect_seed
    assert staged_archiver["collection"].dropped is expect_seed
    assert ("stop archiver-recorder" in _verbs(staged_archiver["cmds"])) is expect_seed


def test_seeder_authenticates_with_the_project_dotenv_password(stubbed_start, staged_archiver):
    """Read from the project's own `.env` by name — never from whatever the
    ambient environment happens to export for another deployment's store."""
    stubbed_start.start(detached=True)

    assert staged_archiver["store"]["password"] == "s3cret"


@pytest.mark.usefixtures("captured_argv")
def test_deploy_without_the_store_service_stages_nothing(stubbed_start, monkeypatch):
    """A project that reads a store someone else runs must never have its history
    seeded by a local deploy."""
    staged: list = []
    monkeypatch.setattr(
        container_lifecycle, "_stage_archiver_store", lambda *a, **k: staged.append(a)
    )

    stubbed_start.start(detached=True)

    assert staged == []


def test_pymongo_preflight_aborts_before_any_container_work(stubbed_start, monkeypatch, tmp_path):
    """Naming the install in seconds beats an ImportError after a minutes-long
    image build, so the check sits beside the token mint, not at the seeder."""
    import sys

    ran: list = []
    monkeypatch.chdir(tmp_path)
    stubbed_start.config = dict(ARCHIVER_CONFIG)
    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config: ["docker", "compose"]
    )
    monkeypatch.setattr(container_lifecycle, "_ensure_service_tokens", lambda *a, **k: None)
    monkeypatch.setattr(
        container_lifecycle, "_build_project_image", lambda *a, **k: ran.append("build")
    )
    scoped(
        monkeypatch, container_lifecycle, "subprocess", run=lambda *a, **k: ran.append("compose")
    )
    # A None entry in sys.modules is what an incomplete environment looks like to
    # `import pymongo` — the import machinery raises ImportError without touching
    # the installed package.
    monkeypatch.setitem(sys.modules, "pymongo", None)

    with pytest.raises(ArchiverClientMissingError) as exc_info:
        stubbed_start.start(detached=True)
    assert ran == []
    assert "pip install --upgrade osprey-framework" in exc_info.value.remedy


def test_pymongo_preflight_refusal_names_the_interpreter(monkeypatch):
    """The refusal has to say WHICH environment is missing pymongo.

    A `dependencies:` entry in the build profile installs into the project's
    `build/.venv`, its recorded pyproject.toml and its image — never into the
    interpreter running the CLI, which reads the store's seed manifest. An operator who
    has declared pymongo and still sees this refusal has already tried the
    obvious lever, so the reason names `sys.executable` and says that entry is
    not the one, rather than repeating "pymongo is not installed" at them.
    """
    import sys

    monkeypatch.setitem(sys.modules, "pymongo", None)

    with pytest.raises(ArchiverClientMissingError) as exc_info:
        container_lifecycle._preflight_archiver_pymongo(dict(ARCHIVER_CONFIG))

    reason = exc_info.value.reason
    assert sys.executable in reason
    assert "build/.venv" in reason
    assert "dependencies:" in reason


def test_pymongo_preflight_refusal_is_a_precondition_not_a_bug():
    """It must leave `up` through the precondition handler, not the catch-all.

    `deploy_cmd.up_verb` renders `DeploymentPreconditionError` as a refusal with
    a remedy and renders everything else as "Deployment failed". A bare
    RuntimeError here would be indistinguishable from a genuine bug — which is
    exactly what DeploymentPreconditionError's own docstring forbids.
    """
    assert issubclass(ArchiverClientMissingError, DeploymentPreconditionError)


def test_pymongo_preflight_is_silent_without_the_store_service():
    """No archiver in the deploy, no dependency to demand."""
    container_lifecycle._preflight_archiver_pymongo({"deployed_services": ["event_dispatcher"]})


def test_health_poll_returns_once_the_store_answers(monkeypatch):
    """A store on a fresh volume creates its admin user before it accepts
    connections, so early refusals are expected rather than fatal."""
    monkeypatch.setattr(container_lifecycle.time, "sleep", lambda seconds: None)
    collection = _FakeCollection(fail_pings=3)

    container_lifecycle._wait_for_archiver_store(
        collection, time.monotonic() + container_lifecycle._ARCHIVER_HEALTH_TIMEOUT_S
    )
    assert collection.admin.pings == 4


def test_health_poll_is_bounded(monkeypatch):
    """An unreachable store fails the deploy with the store named, rather than
    leaving `osprey up` polling forever."""
    monkeypatch.setattr(container_lifecycle.time, "sleep", lambda seconds: None)
    collection = _FakeCollection(fail_pings=10_000)

    with pytest.raises(RuntimeError, match="did not become reachable"):
        container_lifecycle._wait_for_archiver_store(collection, time.monotonic() - 1)


@pytest.mark.usefixtures("staged_archiver")
def test_missing_store_password_aborts_with_the_variable_named(
    stubbed_start, monkeypatch, tmp_path
):
    """Without the credential the store is created with, the seeder cannot open
    the store it is staging — and the fix is a named variable."""
    (tmp_path / ".env").write_text("")
    monkeypatch.delenv("MONGO_ROOT_PASSWORD", raising=False)

    with pytest.raises(RuntimeError, match="MONGO_ROOT_PASSWORD"):
        stubbed_start.start(detached=True)


def test_reapply_anchors_on_the_persisted_t0_not_a_fresh_one(monkeypatch, tmp_path):
    """The re-apply must land on the anchor the running world is already on.

    Minting a fresh T0 would slide the live VA's events, the seeded logbook and
    the archive's event windows to an instant nobody asked for, as a side effect
    of a deploy that was only supposed to rebuild the store. Reading the anchor
    is `osprey.simulation.apply.persisted_apply_time`'s job (and is tested
    there); what this pins is that the deploy passes what it read straight
    through to `apply_scenarios` as `now`.
    """
    from datetime import UTC, datetime

    from osprey.simulation import apply as apply_mod

    anchor = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)
    forwarded: dict = {}

    def _record(
        project_dir,  # noqa: ARG001 - apply_scenarios's project dir, the rest in **kwargs
        names,
        **kwargs,
    ):
        forwarded.update(names=names, **kwargs)
        return apply_mod.ApplyResult(active=tuple(names), logbook_seeded=0, purged=False)

    monkeypatch.setattr(apply_mod, "persisted_apply_time", lambda config, project_dir: anchor)
    monkeypatch.setattr(apply_mod, "apply_scenarios", _record)
    _active_in_the_view(monkeypatch, ["rf-thermal"])

    archive_job = object()
    container_lifecycle._reapply_active_scenarios({}, tmp_path, archive_job)

    assert forwarded["names"] == ["nominal", "rf-thermal"]
    assert forwarded["now"] == anchor
    # The rewrite runs in the start's own archive job, not one built afresh.
    assert forwarded["archive_job"] is archive_job
    # The logbook is a knob change's business only if the narrative changed, and
    # it did not — purging ARIEL here would destroy history nobody asked to touch.
    assert forwarded["seed_logbook"] is False
    # The base was just rebuilt by this deploy: only the set's event windows go
    # onto it, and the past sessions are not this deploy's to replace.
    assert forwarded["rebuild"] is False
    assert forwarded["seed_sessions"] is False
    # The deploy states its own time for a store open and hands it down here too.
    assert forwarded["store_deadline_s"] == container_lifecycle._ARIEL_STORE_DEADLINE_S


def _active_in_the_view(monkeypatch, names: list[str]) -> None:
    """A render whose simulator view exists and whose state file records ``names``."""
    from osprey.simulation import apply as apply_mod
    from osprey_connectors.simulation import state as state_mod

    monkeypatch.setattr(apply_mod, "view_scenarios", lambda project_dir: {})
    monkeypatch.setattr(state_mod, "read_active_state", lambda state_dir: (names, None))


def test_the_seed_state_is_the_channel_set_of_the_render_s_simulator_view(tmp_path):
    """The seeded channel set is the view the Virtual Accelerator serves, read
    from the RENDER (``build/data/simulator``) with the active set and anchor
    the state file records. The start fingerprints that channel set without a
    model, so it has to be the set the archive job's composite archives."""
    from osprey.simulation import archive_job
    from tests._simulator_view import write_texture_view

    write_texture_view(tmp_path / "build", {"SR:BPM1:X": {"start": 0.5}})
    (tmp_path / "build" / "config.yml").write_text("{}\n")

    addresses, names, applied_at_s = container_lifecycle._archive_seed_state({}, tmp_path)

    assert addresses == ["SR:BPM1:X"]
    with archive_job.open_archive(tmp_path, names, applied_at_s) as archive:
        assert archive.addresses == addresses
        assert archive.series("SR:BPM1:X", [1_760_000_000.0]) == [0.5]


def test_the_seed_state_leaves_out_the_channel_that_counts_a_stream(tmp_path):
    """A channel whose behaviour states ``counts`` is no part of the seeded history,
    and the start fingerprints the set the archive job's composite archives."""
    from osprey.simulation import archive_job
    from tests._simulator_view import write_texture_view

    view = write_texture_view(
        tmp_path / "build",
        {"CAM1:image": {}, "CAM1:count": {"value_type": "int"}, "SR:BPM1:X": {"start": 0.5}},
    )
    variables = json.loads((view / "variables.json").read_text(encoding="utf-8"))
    for channel in variables["channels"]:
        if channel["address"] == "CAM1:image":
            channel.update(value_type="waveform", shape=[4])
    (view / "variables.json").write_text(json.dumps(variables), encoding="utf-8")
    seeds = json.loads((view / "behaviours.json").read_text(encoding="utf-8"))
    seeds["behaviours"]["CAM1:image"] = {"start": [1.0, 2.0, 3.0, 4.0], "stream": {"rate_hz": 1.0}}
    seeds["behaviours"]["CAM1:count"] = {"counts": "CAM1:image"}
    (view / "behaviours.json").write_text(json.dumps(seeds), encoding="utf-8")
    (tmp_path / "build" / "config.yml").write_text("{}\n")

    addresses, names, applied_at_s = container_lifecycle._archive_seed_state({}, tmp_path)

    assert addresses == ["CAM1:image", "SR:BPM1:X"]
    with archive_job.open_archive(tmp_path, names, applied_at_s) as archive:
        assert archive.addresses == addresses


def test_the_seed_state_refuses_a_render_without_a_simulator_view(tmp_path):
    """No view, no seed: an archive seeded with a namespace the deployment does
    not serve is indistinguishable from that deployment's history."""
    with pytest.raises(RuntimeError, match="no simulator view"):
        container_lifecycle._archive_seed_state({}, tmp_path)


def test_the_start_solves_no_model_to_decide_the_seed(tmp_path, monkeypatch):
    """The channel set and the scenario state are read from files alone: the
    model's engine is installed in the virtual accelerator's image, not here."""
    from osprey_connectors.simulation import archive
    from tests._simulator_view import write_texture_view

    write_texture_view(tmp_path / "build", {"SR:BPM1:X": {"start": 0.5}})
    (tmp_path / "build" / "config.yml").write_text("{}\n")

    def _no_model(*args, **kwargs):
        raise AssertionError("the start built the archive composite")

    monkeypatch.setattr(archive, "build", _no_model)

    assert container_lifecycle._archive_seed_state({}, tmp_path)[0] == ["SR:BPM1:X"]


def test_reapply_without_a_simulator_view_is_a_no_op(tmp_path):
    """A render with no simulated scenarios has nothing to restore onto the rebuilt base."""
    container_lifecycle._reapply_active_scenarios({}, tmp_path, object())


def test_exported_password_is_used_when_the_dotenv_has_none(
    stubbed_start, staged_archiver, monkeypatch, tmp_path
):
    """`osprey up` is the process that hands compose its environment.

    When the password is exported rather than written to `.env`, the exported
    value is what the store container is created with — so it is also what the
    seeder must authenticate with. (`sim apply` deliberately does NOT do this: it
    runs from anywhere and must not pick up a foreign deployment's credential.)
    """
    (tmp_path / ".env").write_text("")
    monkeypatch.setenv("MONGO_ROOT_PASSWORD", "exported-not-written")

    stubbed_start.start(detached=True)

    assert staged_archiver["store"]["password"] == "exported-not-written"


def test_store_without_a_connection_block_seeds_nothing(stubbed_start, staged_archiver, caplog):
    """A project deploying the store but declaring no connection block cannot be
    seeded. It says so and leaves the store to the normal bring-up rather than
    guessing a host — an empty archive read honestly beats a wrong one."""
    config = {key: value for key, value in ARCHIVER_CONFIG.items() if key != "archiver"}
    stubbed_start.config = config

    with caplog.at_level(logging.WARNING):
        stubbed_start.start(detached=True)

    assert "archiver.mongodb_archiver" in caplog.text
    verbs = _verbs(staged_archiver["cmds"])
    assert "up -d mongodb" not in verbs
    assert staged_archiver["seeded"] == []
    assert not staged_archiver["collection"].dropped


def test_authentication_is_retried_while_a_fresh_volume_initializes(monkeypatch):
    """A FRESH volume refuses authentication before it has created its root user.

    mongod accepts connections before it applies MONGO_INITDB_ROOT_PASSWORD, so a
    probe landing in that window is refused by a store that is about to be
    perfectly healthy. Treating that as terminal aborts the FIRST deploy of every
    new project — intermittently, depending on which side of the race the probe
    lands, which is the worst way for it to fail.
    """
    from pymongo.errors import OperationFailure

    monkeypatch.setattr(container_lifecycle.time, "sleep", lambda seconds: None)
    collection = _FakeCollection()
    refusals = [3]

    def _initializing(_name):
        collection.admin.pings += 1
        if refusals[0] > 0:
            refusals[0] -= 1
            raise OperationFailure("Authentication failed.", code=18)
        return {"ok": 1}

    collection.admin.command = _initializing

    container_lifecycle._wait_for_archiver_store(
        collection,
        time.monotonic() + container_lifecycle._ARCHIVER_HEALTH_TIMEOUT_S,
        "osprey@localhost:27017",
    )
    assert collection.admin.pings == 4


def test_authentication_failure_past_the_grace_window_fails_with_the_cause(monkeypatch):
    """After the store has had time to initialize, the SAME error means the
    stale-volume shape instead: a rotated password against a volume that keeps
    the credentials it was created with. That will never succeed, so it fails
    with the cause named rather than consuming the full reachability budget."""
    from pymongo.errors import OperationFailure

    monkeypatch.setattr(container_lifecycle.time, "sleep", lambda seconds: None)
    # Collapse the grace window so the refusal is read as final immediately.
    monkeypatch.setattr(container_lifecycle, "_ARCHIVER_AUTH_GRACE_S", 0.0)
    collection = _FakeCollection()

    def _refuse(_name):
        collection.admin.pings += 1
        raise OperationFailure("Authentication failed.", code=18)

    collection.admin.command = _refuse

    with pytest.raises(RuntimeError, match="rejected the credentials"):
        container_lifecycle._wait_for_archiver_store(
            collection,
            time.monotonic() + container_lifecycle._ARCHIVER_HEALTH_TIMEOUT_S,
            "osprey@localhost:27017",
        )
    # Terminal on the first refusal once the grace window has passed — it will
    # not start working, and the full budget would only delay the diagnosis.
    assert collection.admin.pings == 1


def test_a_non_auth_operation_failure_is_not_swallowed(monkeypatch):
    """Only AuthenticationFailed gets the grace/stale-volume treatment; any other
    server-side command failure propagates as itself rather than being retimed
    into a credentials message that would misdirect the reader."""
    from pymongo.errors import OperationFailure

    monkeypatch.setattr(container_lifecycle.time, "sleep", lambda seconds: None)
    collection = _FakeCollection()

    def _fail(_name):
        raise OperationFailure("not authorized on admin", code=13)

    collection.admin.command = _fail

    with pytest.raises(OperationFailure, match="not authorized"):
        container_lifecycle._wait_for_archiver_store(
            collection, time.monotonic() + 5, "osprey@localhost:27017"
        )


def test_a_failed_reapply_names_the_command_that_fixes_it(monkeypatch, tmp_path):
    """The manifest is already written by this point, so the next deploy reads
    MATCH and skips both the reseed and this step — leaving a clean base under a
    faulted machine forever. The error has to hand over the one command that
    repairs it, because retrying the deploy will not."""
    from osprey.simulation import apply as apply_mod

    def _boom(*args, **kwargs):
        raise RuntimeError("store went away")

    monkeypatch.setattr(apply_mod, "apply_scenarios", _boom)
    _active_in_the_view(monkeypatch, ["rf-thermal"])

    with pytest.raises(RuntimeError, match=r"osprey sim apply rf-thermal") as caught:
        container_lifecycle._reapply_active_scenarios({}, tmp_path, object())

    assert "shows a clean machine" in str(caught.value)
    # The cause is chained rather than replaced — the original failure is what a
    # maintainer needs, the recovery is what the operator needs.
    assert isinstance(caught.value.__cause__, RuntimeError)


def test_a_recorder_that_will_not_stop_is_reported(stubbed_start, staged_archiver, caplog):
    """A recorder still running writes into the collection being dropped. The
    rebuild is still right, but the breach of the quiesce invariant must be
    visible rather than swallowed by a return code nobody reads."""
    staged_archiver["returncode"] = 1

    with caplog.at_level(logging.WARNING):
        stubbed_start.start(detached=True)

    assert "archiver-recorder" in caplog.text
    # Reported, not fatal: the seed still ran.
    assert len(staged_archiver["seeded"]) == 1


@pytest.mark.parametrize(
    ("configured", "expected"),
    [("snappy", "snappy"), (None, "zstd")],
)
def test_compression_comes_from_the_service_block_not_the_knobs(
    stubbed_start, staged_archiver, configured, expected
):
    """The block compressor is a property of the SERVER, not of the archive's
    shape, so it lives at `services.mongodb.compression` and deliberately not in
    SeedKnobs. The seeder is handed it from that path, and it reaches the
    fingerprint from there — which is what makes changing the compressor a
    reported reseed rather than a store that is half one codec and half another.
    """
    config = dict(ARCHIVER_CONFIG)
    config["services"] = {"mongodb": {"port_host": 27017}}
    if configured is not None:
        config["services"]["mongodb"]["compression"] = configured
    stubbed_start.config = config

    stubbed_start.start(detached=True)

    assert staged_archiver["seeded"][0]["kwargs"]["compression"] == expected


def test_the_graph_store_wait_outlasts_its_own_healthcheck_start_period():
    """The deploy's bolt wait must cover the first start the template budgets for.

    The template's ``start_period`` is the container's own estimate of how long
    a first start takes — fetch the n10s jar, initialize a fresh store, wait out
    the JVM. The host-side wait was shorter than that, so on a first deploy it
    gave up while the store was doing exactly what the template says it does,
    and the corpus seed was skipped. Nothing failed: the deployment came up with
    an empty graph, which reads as a store nobody seeded rather than a wait that
    was too short. Pinned as a pair, because either number alone looks fine.
    """
    import re

    import osprey

    template = (
        Path(osprey.__file__).parent
        / "templates"
        / "services"
        / "graphdb"
        / "docker-compose.yml.j2"
    ).read_text(encoding="utf-8")

    match = re.search(r"start_period:\s*(\d+)s", template)
    assert match, "no healthcheck start_period found in the graphdb template"
    start_period_s = float(match.group(1))

    assert start_period_s < container_lifecycle._GRAPHDB_HEALTH_TIMEOUT_S, (
        f"the bolt wait ({container_lifecycle._GRAPHDB_HEALTH_TIMEOUT_S}s) must outlast the "
        f"store's own healthcheck start_period ({start_period_s}s), or a first deploy "
        f"gives up on a container that is still coming up and skips the corpus seed"
    )


def test_the_auth_grace_sits_between_the_healthcheck_and_the_reachability_budget():
    """The 15/45/180 ordering documented at ``_ARCHIVER_AUTH_GRACE_S`` IS the design.

    Each constant is pinned somewhere already, but only in isolation: nothing
    compared them, so moving the template's ``start_period`` — the one the
    comment says "this has to move with it" — inverted the relationship
    silently. Below the start_period, a fresh volume's normal root-user
    creation is reported as a wrong password and the first deploy of every new
    project aborts. Above the reachability budget, the grace never expires and
    a genuinely stale volume burns the full budget for a diagnosis that was
    available in seconds.
    """
    import re

    import osprey

    template = (
        Path(osprey.__file__).parent
        / "templates"
        / "services"
        / "mongodb"
        / "docker-compose.yml.j2"
    ).read_text(encoding="utf-8")

    match = re.search(r"start_period:\s*(\d+)s", template)
    assert match, "no healthcheck start_period found in the mongodb template"
    start_period_s = float(match.group(1))

    assert start_period_s < container_lifecycle._ARCHIVER_AUTH_GRACE_S, (
        f"the auth grace ({container_lifecycle._ARCHIVER_AUTH_GRACE_S}s) must outlast the "
        f"store's own healthcheck start_period ({start_period_s}s), or a fresh volume's "
        "root-user creation is reported as a wrong password"
    )
    assert (
        container_lifecycle._ARCHIVER_AUTH_GRACE_S < container_lifecycle._ARCHIVER_HEALTH_TIMEOUT_S
    ), (
        f"the auth grace ({container_lifecycle._ARCHIVER_AUTH_GRACE_S}s) must expire inside the "
        f"reachability budget ({container_lifecycle._ARCHIVER_HEALTH_TIMEOUT_S}s), or a stale "
        "volume burns the whole budget before saying so"
    )


# ---------------------------------------------------------------------------
# The shared half of the env chain, at the store preflight's read site
# ---------------------------------------------------------------------------
# The deployment's environment is a two-file chain at the repo root —
# ``.env.shared`` (committed defaults) below ``.env`` (host-local secrets).
# The preflight below never opens the first of those files: it calls
# ``parse_dotenv_file(env_path)``, which names the LOCAL one, and reads
# ``os.environ`` for everything else. So a value living only in the shared half
# reaches it by one indirect route — the CLI entry point loads the whole chain
# over ``os.environ`` before any deploy code runs.
#
# The site gets both cells: the value in the shared file alone, and the same
# value once that entry-point load has happened. The pair is the measurement.
# What it records is pinned as observed, including where the observation is that
# the shared half is not seen at all.

#: Obviously-fake stand-ins throughout this section. None is a credential.
SHARED_HALF_CREDENTIAL = "shared-half-fixture-credential"
VOLUME_BORN_WITH = "the-credential-the-volume-was-born-with"
CHAIN_PROJECT = "demo-deployment"


def _write_shared_half(repo: Path, text: str) -> Path:
    """Lay down the chain's committed-defaults file beside the local one."""
    from osprey_connectors.dotenv import ENV_SHARED_FILENAME

    path = repo / ENV_SHARED_FILENAME
    path.write_text(text, encoding="utf-8")
    return path


def _load_the_entry_point_chain(monkeypatch, repo: Path) -> None:
    """Run the load ``osprey <verb>`` performs before it reaches any deploy code.

    ``osprey.cli.main`` calls this first thing, cwd-rooted, with override
    semantics, so by the time a provisioner runs ``os.environ`` carries the
    merged chain. Reproduced verbatim rather than simulated with ``setenv``,
    because what is being measured IS that this step is what makes the shared
    half visible downstream.
    """
    import osprey_connectors.config as config

    monkeypatch.setattr(config, "_dotenv_shell_overrides", {})
    monkeypatch.chdir(repo)
    config.load_project_dotenv()


class _StoreRuntime:
    """Answers the two argv shapes the stale-volume preflight builds.

    Argv-shaped rather than a mock of the probe: the subject is which questions
    the deploy asks the runtime, so a stand-in that accepted anything would pass
    while the real command was wrong.
    """

    def __init__(self, volumes: list[str], container_env: dict[str, dict[str, str]]):
        self.volumes = volumes
        self.container_env = container_env

    def __call__(self, cmd, **kwargs):
        argv = list(cmd)[1:]  # drop the runtime binary
        if argv[:2] == ["volume", "ls"]:
            return subprocess.CompletedProcess(list(cmd), 0, stdout="\n".join(self.volumes))
        if argv[:2] == ["container", "inspect"]:
            env = self.container_env.get(argv[2])
            if env is None:
                return subprocess.CompletedProcess(list(cmd), 1, stdout="")
            lines = "\n".join(f"{k}={v}" for k, v in env.items())
            return subprocess.CompletedProcess(list(cmd), 0, stdout=lines)
        return subprocess.CompletedProcess(list(cmd), 0, stdout="")


@pytest.fixture
def store_preflight(monkeypatch):
    """One store, one surviving volume whose container holds a different value.

    The mismatch is the setup, not the assertion: whether the preflight *sees*
    it is what each test below records.
    """
    monkeypatch.delenv("MONGO_ROOT_PASSWORD", raising=False)
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config: ["docker", "compose"]
    )
    scoped(
        monkeypatch,
        container_lifecycle,
        "subprocess",
        run=_StoreRuntime(
            volumes=[f"{CHAIN_PROJECT}_archiver_mongodb_data"],
            container_env={
                f"{CHAIN_PROJECT}-archiver-mongodb": {
                    "MONGO_INITDB_ROOT_PASSWORD": VOLUME_BORN_WITH
                }
            },
        ),
    )

    def _run(repo: Path):
        config = {"deployed_services": ["mongodb"], "project_name": CHAIN_PROJECT}
        container_lifecycle._preflight_stale_store_volumes(config, set(), repo / ".env")

    return _run


def test_a_shared_only_store_credential_that_the_volume_rejects_is_not_caught(
    store_preflight, tmp_path
):
    """The preflight's disagreement rule cannot see a shared-half credential.

    ``.env.shared`` names a credential the surviving volume was never
    initialized with, which is exactly the state this check exists to refuse.
    It does not refuse it: the effective value it computes is empty (it parsed
    the local ``.env``, which does not exist), and an empty value never
    disagrees with anything. The deploy proceeds and the store's own
    authentication failure arrives minutes later instead.

    Pinned as it behaves. A change that makes this raise is a change in which
    file the preflight reads — the signal, not a break.
    """
    _write_shared_half(tmp_path, f"MONGO_ROOT_PASSWORD={SHARED_HALF_CREDENTIAL}\n")

    store_preflight(tmp_path)  # no refusal


def test_the_same_shared_only_credential_is_refused_after_the_entry_point_chain_load(
    store_preflight, monkeypatch, tmp_path
):
    """The route by which the shared half reaches the preflight at all.

    Same files, same runtime answers, with the one step a real ``osprey up``
    takes first. The chain load puts the shared value in ``os.environ``, the
    effective value stops being empty, and the disagreement with the container
    is found before anything starts.
    """
    _write_shared_half(tmp_path, f"MONGO_ROOT_PASSWORD={SHARED_HALF_CREDENTIAL}\n")

    _load_the_entry_point_chain(monkeypatch, tmp_path)

    with pytest.raises(RuntimeError) as excinfo:
        store_preflight(tmp_path)
    message = str(excinfo.value)
    assert "archiver_mongodb_data" in message
    # The report names the store and the file, never either credential.
    assert SHARED_HALF_CREDENTIAL not in message
    assert VOLUME_BORN_WITH not in message


# ---------------------------------------------------------------------------
# The Python prediction of the worker's image vs. the rendered compose default
#
# Two derivations of one fact. `_worker_image_target` answers, before compose
# has been written, which image the worker will run — and that answer is what
# decides whether `osprey up` builds the project image at all. The rendered
# document decides what the worker ACTUALLY runs. A disagreement between them
# is silent in both directions: a build for a tag nothing references, or a
# reference to a tag nothing built.
#
# So the two are asserted equal here rather than by reading the code, across
# both image axes (unset and set) and each worker-config shape that reaches a
# different layer of the fallback chain. The value is also pinned literally in
# each case: parity alone would still hold if BOTH sides ignored the axes.
# ---------------------------------------------------------------------------

#: The axis variables, cleared before every parity case — an exported
#: ``OSPREY_IMAGE_TAG`` in the developer's shell otherwise reaches both sides.
_IMAGE_AXIS_VARS = ("OSPREY_IMAGE_REGISTRY", "OSPREY_IMAGE_TAG")

#: A complete image reference a profile pinned itself. No axis may edit it:
#: naming an image outright names a whole coordinate, registry included.
_PINNED_WORKER_IMAGE = "ghcr.io/vendor/prebuilt-worker:4.2"


def _parity_config(worker_cfg: dict | None) -> dict:
    """A deploy config whose only variable is the ``dispatch_worker`` block."""
    return {
        "project_name": "parity-proj",
        "project_root": "/r/parity-proj",
        "services": {"dispatch_worker": worker_cfg},
        "deployed_services": ["dispatch_worker"],
        "system": {"timezone": "UTC"},
    }


def _rendered_worker_image(config: dict) -> str:
    """The image the worker's compose service renders, minus the compose layer.

    Rendered through an Environment rooted at the packaged templates directory
    because the template imports the shared network-axis macros, and an import
    needs a loader. The ``${OSPREY_WORKER_IMAGE:-...}`` wrapper is stripped: it
    is the compose-time layer, which ``_worker_image_target`` reads from its
    ``env`` argument rather than from the document.
    """
    from importlib import resources

    import yaml
    from jinja2 import Environment, FileSystemLoader

    from osprey.deployment.compose_generator import _inject_project_metadata

    templates_root = resources.files("osprey").joinpath("templates")
    jinja_env = Environment(loader=FileSystemLoader(str(templates_root)), autoescape=False)
    template = jinja_env.get_template("services/dispatch_worker/docker-compose.yml.j2")
    rendered = yaml.safe_load(template.render(**_inject_project_metadata(config)))

    image = rendered["services"]["dispatch-worker-1"]["image"]
    prefix = "${OSPREY_WORKER_IMAGE:-"
    assert image.startswith(prefix) and image.endswith("}"), image
    return image[len(prefix) : -1]


_AXES_UNSET: dict[str, str] = {}
_AXES_SET = {
    "OSPREY_IMAGE_REGISTRY": "registry.example.org/beam",
    "OSPREY_IMAGE_TAG": "2026.08.19",
}

#: Each axis setting with the project image it must produce.
_AXIS_CASES = [
    pytest.param(_AXES_UNSET, "parity-proj:local", id="axes-unset"),
    pytest.param(_AXES_SET, "registry.example.org/beam/parity-proj:2026.08.19", id="axes-set"),
]

#: The same settings alone, for the outcomes no axis may change.
_AXIS_ENV_CASES = [
    pytest.param(_AXES_UNSET, id="axes-unset"),
    pytest.param(_AXES_SET, id="axes-set"),
]


def _set_image_axes(monkeypatch, axes: dict[str, str]) -> None:
    """Put the process env in exactly the axis state a case describes."""
    for var in _IMAGE_AXIS_VARS:
        monkeypatch.delenv(var, raising=False)
    for var, value in axes.items():
        monkeypatch.setenv(var, value)


_WORKER_CFG_CASES = [
    # A `dispatch_worker:` mapping — _inject_project_metadata's setdefault
    # supplies the image, so the template's own default never fires.
    pytest.param({}, False, id="worker-block-present"),
    # A null `dispatch_worker:` key (legal YAML). The setdefault's isinstance
    # guard skips it, exposing the template-level `default(osprey_images.worker)`.
    pytest.param(None, False, id="null-worker-key"),
    # A profile that pinned its own image: layer 2 wins on both sides.
    pytest.param({"image": _PINNED_WORKER_IMAGE}, True, id="per-service-override"),
]


@pytest.mark.parametrize("axes, axis_image", _AXIS_CASES)
@pytest.mark.parametrize("worker_cfg, pinned", _WORKER_CFG_CASES)
def test_worker_image_target_parity_with_rendered_worker_default(
    monkeypatch, axes, axis_image, worker_cfg, pinned
):
    """``_worker_image_target`` predicts exactly what the worker service renders."""
    _set_image_axes(monkeypatch, axes)

    config = _parity_config(worker_cfg)
    expected = _PINNED_WORKER_IMAGE if pinned else axis_image

    predicted = container_lifecycle._worker_image_target(config, env={})
    assert predicted == _rendered_worker_image(config), (
        "the Python prediction and the rendered compose default must be the "
        "same image — they are one fact derived twice"
    )
    assert predicted == expected


@pytest.mark.parametrize("axes, axis_image", _AXIS_CASES)
def test_project_image_build_target_parity_with_rendered_worker_default(
    monkeypatch, axes, axis_image
):
    """What ``osprey up`` builds is the tag the worker service references.

    The build target is the same prediction seen from the other end: with
    nothing pinned, the image the host builds and tags has to be the one the
    rendered document names, or the worker starts against a tag that exists
    nowhere. Asserted for the build command's own ``-t`` too — the target is
    only a claim until the argv carries it.
    """
    _set_image_axes(monkeypatch, axes)

    config = _parity_config({})

    build_target = container_lifecycle._project_image_build_target(config, env={})
    assert build_target == _rendered_worker_image(config)
    assert build_target == axis_image

    cmd = container_lifecycle._project_image_build_cmd(config, "docker", "/proj")
    assert cmd[cmd.index("-t") + 1] == build_target


@pytest.mark.parametrize("axes", _AXIS_ENV_CASES)
def test_a_pinned_worker_image_builds_nothing_under_either_axis(monkeypatch, axes):
    """The build gate reads the prediction, so a pin skips the build, axes or not.

    A profile that pinned its worker image wants a prebuilt one; the axes must
    not turn that into a build of an image the worker will never run.
    """
    _set_image_axes(monkeypatch, axes)

    pinned = _parity_config({"image": _PINNED_WORKER_IMAGE})
    # The always-deployed agent-record is pinned too, or it alone builds.
    pinned["services"]["agent_record"] = {"image": _PINNED_WORKER_IMAGE}
    assert container_lifecycle._project_image_build_target(pinned, env={}) is None

    override = _parity_config({})
    assert (
        container_lifecycle._project_image_build_target(
            override, env={"OSPREY_WORKER_IMAGE": _PINNED_WORKER_IMAGE}
        )
        is None
    )


# ---------------------------------------------------------------------------
# The lowercase-proxy advisory on the env chain
# ---------------------------------------------------------------------------
#
# Every container the deployment starts is handed HTTP_PROXY / HTTPS_PROXY /
# NO_PROXY under both spellings, both taken from the UPPERCASE chain name, so a
# value the chain holds only under the lowercase name misses every container
# that does not read the chain wholesale. The advisory names the file and the
# variable, never the value.


def _chain_repo(tmp_path: Path, *, shared: str | None = None, local: str | None = None) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    if shared is not None:
        (root / ".env.shared").write_text(shared, encoding="utf-8")
    if local is not None:
        (root / ".env").write_text(local, encoding="utf-8")
    return root


def test_lowercase_no_proxy_without_an_uppercase_twin_is_named(tmp_path, caplog):
    """The sharp case from the issue: an uppercase proxy beside a lowercase bypass list."""
    repo = _chain_repo(
        tmp_path,
        shared="HTTPS_PROXY=http://proxy.example.com:8080\nno_proxy=idp.example.com,localhost\n",
    )

    with caplog.at_level(logging.WARNING):
        findings = container_lifecycle._warn_lowercase_proxy_names(repo)

    assert findings == [(".env.shared", "no_proxy")]
    message = caplog.text
    assert ".env.shared" in message
    assert "no_proxy" in message
    assert "NO_PROXY" in message
    # Names only, never values.
    assert "idp.example.com" not in message
    assert "proxy.example.com" not in message


def test_a_lowercase_name_with_its_uppercase_twin_set_anywhere_in_the_chain_is_fine(
    tmp_path, caplog
):
    """The twin can sit in either file: the chain is read merged, later winning."""
    repo = _chain_repo(
        tmp_path,
        shared="https_proxy=http://proxy.example.com:8080\n",
        local="HTTPS_PROXY=http://proxy.example.com:8080\n",
    )

    with caplog.at_level(logging.WARNING):
        findings = container_lifecycle._warn_lowercase_proxy_names(repo)

    assert findings == []
    assert "https_proxy" not in caplog.text


def test_the_local_file_is_named_when_it_is_the_one_that_sets_the_lowercase_name(tmp_path):
    repo = _chain_repo(
        tmp_path,
        shared="http_proxy=http://a.example.com:8080\n",
        local="http_proxy=http://b.example.com:8080\n",
    )

    assert container_lifecycle._warn_lowercase_proxy_names(repo) == [(".env", "http_proxy")]


def test_the_advisory_fires_on_every_deployment(tmp_path, caplog):
    """Every container is handed each proxy setting from its uppercase name
    only, whether or not the deployment renders web terminals."""
    repo = _chain_repo(tmp_path, shared="https_proxy=http://proxy.example.com:8080\n")

    with caplog.at_level(logging.WARNING):
        findings = container_lifecycle._warn_lowercase_proxy_names(repo)

    assert findings == [(".env.shared", "https_proxy")]
    assert "HTTPS_PROXY" in caplog.text
    # Names only, never values.
    assert "proxy.example.com" not in caplog.text


def test_a_lowercase_name_beside_an_empty_uppercase_twin_is_named(tmp_path, caplog):
    """An uppercase line with no value is no twin: the stack writes neither
    spelling for it, so the lowercase value still reaches no container."""
    repo = _chain_repo(
        tmp_path,
        shared="HTTPS_PROXY=\nhttps_proxy=http://proxy.example.com:8080\n",
    )

    with caplog.at_level(logging.WARNING):
        findings = container_lifecycle._warn_lowercase_proxy_names(repo)

    assert findings == [(".env.shared", "https_proxy")]
    assert "proxy.example.com" not in caplog.text


def test_an_empty_lowercase_name_is_not_named(tmp_path, caplog):
    """A lowercase line with no value carries nothing the stack could miss."""
    repo = _chain_repo(tmp_path, shared="no_proxy=\n")

    with caplog.at_level(logging.WARNING):
        findings = container_lifecycle._warn_lowercase_proxy_names(repo)

    assert findings == []
    assert "no_proxy" not in caplog.text


def test_a_repo_with_no_chain_files_is_silent(tmp_path):
    repo = _chain_repo(tmp_path)

    assert container_lifecycle._warn_lowercase_proxy_names(repo) == []


# ---------------------------------------------------------------------------
# _start_stack ordering: off-roster terminal containers are removed BEFORE the
# host-port preflight. The orphan holds every port of the index it used to
# serve, so a preflight that ran first would refuse the redeploy that is about
# to reconcile it away.
# ---------------------------------------------------------------------------


def _record_web_deploy(stubbed_start, monkeypatch, tmp_path, order, web_terminals):
    """Wire _start_stack for a web-terminal config, recording the two steps under test.

    The host is answered on both questions a start asks it: the runtime is up,
    and it is the one the deployment record names.
    """
    monkeypatch.chdir(tmp_path)
    stubbed_start.config = {"deployed_services": [], "modules": {"web_terminals": web_terminals}}
    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config=None: ["docker", "compose"]
    )
    monkeypatch.setattr(
        container_lifecycle, "_preflight_host_ports", lambda *a, **k: order.append("ports")
    )
    monkeypatch.setattr(container_lifecycle, "_ensure_service_tokens", lambda *a, **k: None)
    monkeypatch.setattr(container_lifecycle, "_collect_unmet_preconditions", lambda *a, **k: None)
    monkeypatch.setattr(container_lifecycle, "preflight_web_terminals", lambda *a, **k: None)
    monkeypatch.setattr(container_lifecycle, "_build_project_image", lambda *a, **k: None)
    monkeypatch.setattr(
        container_lifecycle, "deploy_up_web_terminals", lambda *a, **k: order.append("web_up")
    )
    monkeypatch.setattr(container_lifecycle, "log_endpoint_summary", lambda *a, **k: None)


def test_start_removes_orphan_terminals_before_the_host_port_preflight(
    stubbed_start, monkeypatch, tmp_path, capsys
):
    order: list[str] = []
    _record_web_deploy(
        stubbed_start, monkeypatch, tmp_path, order, {"enabled": True, "image_source": "local"}
    )

    def _fake_remove(_config):
        order.append("orphans")
        return {"ariel": "als-web-ariel"}

    monkeypatch.setattr(container_lifecycle, "remove_orphan_terminals", _fake_remove)

    stubbed_start.start(detached=True)

    assert order == ["orphans", "ports", "web_up"]
    out = capsys.readouterr().out
    assert "als-web-ariel" in out
    assert "ariel" in out


def test_start_without_web_terminals_reconciles_no_orphans(stubbed_start, monkeypatch, tmp_path):
    order: list[str] = []
    monkeypatch.chdir(tmp_path)
    stubbed_start.config = {"deployed_services": ["event_dispatcher"]}
    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config: ["docker", "compose"]
    )
    monkeypatch.setattr(container_lifecycle, "_preflight_host_ports", lambda *a, **k: None)
    monkeypatch.setattr(container_lifecycle, "_ensure_service_tokens", lambda *a, **k: None)
    monkeypatch.setattr(container_lifecycle, "_build_project_image", lambda *a, **k: None)
    monkeypatch.setattr(
        container_lifecycle,
        "remove_orphan_terminals",
        lambda config: order.append("orphans"),
    )
    scoped(monkeypatch, container_lifecycle, "subprocess", run=lambda *a, **k: completed())
    scoped(
        monkeypatch,
        "osprey.deployment.subprocess_capture",
        "subprocess",
        run=lambda *a, **k: completed(),
    )
    monkeypatch.setattr(container_lifecycle, "log_endpoint_summary", lambda *a, **k: None)

    stubbed_start.start(detached=True)

    assert order == []


def test_a_failed_start_still_clears_the_ca_it_staged(tmp_path, monkeypatch):
    """A build that fails after staging must not leave the operator's bundle in
    the context: the clear runs however the start ends."""
    repo = tmp_path / "repo"
    services = repo / "build" / "services"
    (services / "qmd").mkdir(parents=True)
    (repo / ".env").write_text("A=x\n", encoding="utf-8")
    bundle = tmp_path / "site-ca.pem"
    bundle.write_text("-----BEGIN CERTIFICATE-----\n", encoding="utf-8")
    (services / "docker-compose.0.yml").write_text(
        _service_compose("qmd", "./build/services/qmd", stages_ca=True), encoding="utf-8"
    )
    staged = services / "qmd" / container_lifecycle.SITE_CA_CONTEXT_FILENAME

    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    monkeypatch.setattr(container_lifecycle, "_preflight_host_ports", lambda config, files: None)
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config: ["docker", "compose"]
    )
    monkeypatch.setattr(container_lifecycle, "log_endpoint_summary", lambda config, files: None)
    monkeypatch.setattr(
        container_lifecycle,
        "_build_project_image",
        lambda config, dev, env, ctx=None, compose_files=None: None,
    )
    scoped(
        monkeypatch,
        container_lifecycle,
        "subprocess",
        run=lambda cmd, *args, **kwargs: subprocess.CompletedProcess(
            list(cmd), 0, stdout="", stderr=""
        ),
    )
    seen: list[bool] = []

    def failing_build(cmd, **kwargs):
        if "build" in cmd:
            seen.append(staged.is_file())
            raise subprocess.CalledProcessError(1, list(cmd))

    monkeypatch.setattr(container_lifecycle, "run_captured", failing_build)

    with pytest.raises(subprocess.CalledProcessError):
        container_lifecycle._start_stack(
            {
                "project_name": "proj",
                "deployed_services": ["qmd"],
                "images": {"site_ca": str(bundle)},
            },
            ["build/services/docker-compose.0.yml"],
            repo,
            detached=True,
            dev_mode=True,
            env_path=repo / ".env",
        )

    assert seen == [True], "the build did not run with the CA staged"
    assert not staged.exists(), "a failed start left the operator's CA in the context"


# ---------------------------------------------------------------------------
# Another copy of this repo holds the project name: refuse before the host
# ---------------------------------------------------------------------------


class _Stop(Exception):
    """Raised by the first container-touching step, to end a start that got that far."""


def _ownership_probe_with(monkeypatch, containers=(), *, fails: bool = False):
    """Install a runtime probe that lists *containers* for the project, or cannot answer."""
    from osprey.deployment.container_ownership import Resource

    class _Probe:
        runtime = "docker"

        def containers_for_project(self, project, *, include_stopped=True):  # noqa: ARG002 - RuntimeProbe's signature
            if fails:
                raise RuntimeError("Cannot connect to the Docker daemon")
            return [Resource("container", name, labels) for name, labels in containers]

        def volumes_for_project(self, project):
            return [Resource("volume", f"{project}_data", {})]

    monkeypatch.setattr(container_lifecycle, "_ownership_probe", lambda config, **_: _Probe())


def _start_until_the_host(monkeypatch, tmp_path, *, web_terminals: bool = True):
    """Drive ``_start_stack`` up to its first container-touching step, recording the steps.

    The host is answered on both questions a start asks it: the runtime is up,
    and it is the one the deployment record names.
    """
    touched: list[str] = []
    monkeypatch.setattr(container_lifecycle, "verify_runtime_is_running", lambda config: (True, ""))
    monkeypatch.setattr(
        container_lifecycle, "get_runtime_command", lambda config=None: ["docker", "compose"]
    )
    monkeypatch.setattr(
        container_lifecycle, "_preflight_internal_network_backend", lambda config: None
    )
    monkeypatch.setattr(
        container_lifecycle,
        "_reconcile_orphan_terminals",
        lambda config: touched.append("reconcile"),
    )

    def _ports(config, compose_files):  # noqa: ARG001 - _preflight_host_ports's signature
        touched.append("ports")
        raise _Stop

    monkeypatch.setattr(container_lifecycle, "_preflight_host_ports", _ports)
    monkeypatch.setattr(container_lifecycle, "_web_terminals_enabled", lambda c: web_terminals)
    config = {
        "project_name": "mine",
        "project_root": str(tmp_path),
        "deployed_services": ["event_dispatcher"],
    }
    return config, touched


def _other_copy(path: str = "/elsewhere/mine") -> dict[str, str]:
    from osprey.deployment.compose_generator import REPO_ID_LABEL

    return {
        "com.docker.compose.project": "mine",
        REPO_ID_LABEL: "0123456789ab",
        "com.docker.compose.project.working_dir": path,
    }


def test_up_refuses_another_copys_containers_before_any_container_is_touched(monkeypatch, tmp_path):
    from osprey.deployment.container_ownership import ForeignCheckoutError

    other = tmp_path / "other"
    other.mkdir()
    config, touched = _start_until_the_host(monkeypatch, tmp_path)
    _ownership_probe_with(monkeypatch, [("mine-dispatcher", _other_copy(str(other)))])

    with pytest.raises(ForeignCheckoutError) as excinfo:
        container_lifecycle._start_stack(config, ["docker-compose.yml"], tmp_path, detached=True)

    assert touched == []
    error = excinfo.value
    assert error.summary("osprey up") == (
        "osprey up will not start over containers from another copy of this repo"
    )
    assert "profiles/scratch.yml" in error.extra_remedy
    assert "project_name: mine-scratch" in error.extra_remedy
    assert "OSPREY_PROFILE_VARIANT=scratch" in error.extra_remedy
    assert "osprey build" in error.extra_remedy


def test_up_after_a_move_offers_the_rm_command_and_no_rename(monkeypatch, tmp_path):
    """The other copy is gone: freeing the name is the fix, and the data stays."""
    from osprey.deployment.container_ownership import ForeignCheckoutError

    config, touched = _start_until_the_host(monkeypatch, tmp_path)
    _ownership_probe_with(
        monkeypatch,
        [("mine-a", _other_copy("/nowhere/mine")), ("mine-b", _other_copy("/nowhere/mine"))],
    )

    with pytest.raises(ForeignCheckoutError) as excinfo:
        container_lifecycle._start_stack(config, ["docker-compose.yml"], tmp_path, detached=True)

    assert touched == []
    assert "`docker rm -f mine-a mine-b`" in excinfo.value.remedy
    assert "volumes are untouched and keep their data" in excinfo.value.remedy
    assert excinfo.value.extra_remedy is None


def test_up_with_the_other_copy_on_disk_offers_stop_and_rename(monkeypatch, tmp_path):
    from osprey.deployment.container_ownership import ForeignCheckoutError

    other = tmp_path / "other"
    other.mkdir()
    config, _touched = _start_until_the_host(monkeypatch, tmp_path)
    _ownership_probe_with(monkeypatch, [("mine-a", _other_copy(str(other)))])

    with pytest.raises(ForeignCheckoutError) as excinfo:
        container_lifecycle._start_stack(config, ["docker-compose.yml"], tmp_path, detached=True)

    assert excinfo.value.remedy == (
        f"stop that deployment where it lives: `osprey down --repo {other}`"
    )
    assert "project_name: mine-scratch" in excinfo.value.extra_remedy


def test_up_proceeds_over_its_own_containers(monkeypatch, tmp_path):
    from osprey.deployment.compose_generator import REPO_ID_LABEL, repo_identity

    config, touched = _start_until_the_host(monkeypatch, tmp_path)
    own = {"com.docker.compose.project": "mine", REPO_ID_LABEL: repo_identity(tmp_path)}
    _ownership_probe_with(monkeypatch, [("mine-dispatcher", own)])

    with pytest.raises(_Stop):
        container_lifecycle._start_stack(config, ["docker-compose.yml"], tmp_path, detached=True)

    assert touched == ["reconcile", "ports"]


def test_up_proceeds_over_an_unlabelled_container_of_its_project(monkeypatch, tmp_path):
    config, touched = _start_until_the_host(monkeypatch, tmp_path)
    unlabelled = {"com.docker.compose.project": "mine"}
    _ownership_probe_with(monkeypatch, [("mine-dispatcher", unlabelled)])

    with pytest.raises(_Stop):
        container_lifecycle._start_stack(config, ["docker-compose.yml"], tmp_path, detached=True)

    assert touched == ["reconcile", "ports"]


def test_up_proceeds_when_the_runtime_cannot_be_asked(monkeypatch, tmp_path):
    """No answer is not a refusal: the start's own runtime errors still report it."""
    config, touched = _start_until_the_host(monkeypatch, tmp_path, web_terminals=False)
    _ownership_probe_with(monkeypatch, fails=True)

    with pytest.raises(_Stop):
        container_lifecycle._start_stack(config, ["docker-compose.yml"], tmp_path, detached=True)

    assert touched == ["ports"]


def test_restart_refuses_another_copys_containers_before_its_down(monkeypatch, tmp_path):
    from osprey.deployment.container_ownership import ForeignCheckoutError

    config = {"project_name": "mine", "project_root": str(tmp_path), "deployed_services": []}
    steps: list[str] = []
    monkeypatch.setattr(
        container_lifecycle,
        "_resolve_as_built_inputs",
        lambda repo_root, dev_mode=False: (config, ["docker-compose.yml"], False),
    )
    monkeypatch.setattr(
        container_lifecycle,
        "_preflight_stale_store_volumes",
        lambda *a, **k: steps.append("stale-store"),
    )
    monkeypatch.setattr(
        container_lifecycle, "down_deployment", lambda repo_root: steps.append("down")
    )
    monkeypatch.setattr(container_lifecycle, "_start_as_built", lambda *a, **k: steps.append("up"))
    _ownership_probe_with(monkeypatch, [("mine-dispatcher", _other_copy())])

    with pytest.raises(ForeignCheckoutError):
        container_lifecycle.restart_deployment(tmp_path)

    assert steps == []


# ---------------------------------------------------------------------------
# down acts on what the last start drove: the deployment record's runtime and
# compose project, whatever the setting or a later rebuild says now.
# ---------------------------------------------------------------------------


def _recorded_web_repo(tmp_path, record):
    """A started web-terminal repo whose record holds ``record``."""
    import yaml

    from osprey.deployment.deployment_record import write_deployment_record
    from osprey.deployment.web_terminals.artifacts import write_web_terminal_artifacts
    from tests.deployment.test_compose_invocation import _WEB_STACK_CONFIG, _started_repo

    repo = _started_repo(tmp_path, config=_WEB_STACK_CONFIG)
    config = yaml.safe_load(
        container_lifecycle.as_built_config_path(repo).read_text(encoding="utf-8")
    )
    write_web_terminal_artifacts(config, repo)
    if record is not None:
        write_deployment_record(repo, record)
    return repo


def _host_whose_setting_says_docker(monkeypatch):
    """Every runtime call recorded; the setting, asked, answers docker."""
    from osprey.deployment.runtime_helper import ComposeProvider

    runs: list[dict] = []
    probed: list[str | None] = []
    monkeypatch.delenv("CONTAINER_RUNTIME", raising=False)
    monkeypatch.setattr(
        container_lifecycle, "verify_runtime_is_running", lambda config=None, **_: (True, "")
    )
    for module in (container_lifecycle, provision):
        monkeypatch.setattr(
            module, "get_runtime_command", lambda config=None: ["docker", "compose"]
        )
    monkeypatch.setattr(
        container_lifecycle,
        "_compose_provider",
        lambda config=None, runtime=None: probed.append(runtime) or ComposeProvider.DOCKER_V2,
    )

    def _run(cmd, env=None, **kwargs):
        runs.append({"cmd": list(cmd), "env": dict(env or {})})
        return subprocess.CompletedProcess(list(cmd), 0, "", "")

    for spawner in (
        "osprey.deployment.subprocess_capture",
        "osprey.deployment.web_terminals.provision",
    ):
        scoped(monkeypatch, spawner, "subprocess", run=_run)
    return runs, probed


def test_down_targets_the_recorded_project_after_a_rename(monkeypatch, tmp_path):
    from osprey.deployment.compose_generator import resolve_project_name
    from osprey.deployment.deployment_record import DeploymentRecord

    repo = _recorded_web_repo(tmp_path, DeploymentRecord("docker", "project-a"))
    built = container_lifecycle.load_project_config(
        str(container_lifecycle.as_built_config_path(repo))
    )
    assert resolve_project_name(built) != "project-a"
    runs, _ = _host_whose_setting_says_docker(monkeypatch)

    container_lifecycle.down_deployment(repo)

    downs = [run for run in runs if run["cmd"][-1] == "down"]
    assert len(downs) == 2, runs
    assert [run["env"]["COMPOSE_PROJECT_NAME"] for run in downs] == ["project-a", "project-a"]


def test_down_uses_the_recorded_runtime_in_a_fresh_shell(monkeypatch, tmp_path):
    from osprey.deployment.deployment_record import DeploymentRecord

    repo = _recorded_web_repo(tmp_path, DeploymentRecord("podman", "project-a"))
    runs, probed = _host_whose_setting_says_docker(monkeypatch)

    container_lifecycle.down_deployment(repo)

    downs = [run for run in runs if run["cmd"][-1] == "down"]
    assert len(downs) == 2, runs
    assert [run["cmd"][0] for run in downs] == ["podman", "podman"]
    assert probed and set(probed) == {"podman"}


def test_down_with_no_record_sweeps_by_label_only(monkeypatch, tmp_path):
    repo = _recorded_web_repo(tmp_path, None)
    runs, _ = _host_whose_setting_says_docker(monkeypatch)
    swept: list = []
    monkeypatch.setattr(
        container_lifecycle,
        "_down_by_label",
        lambda config, root, **kwargs: swept.append((Path(root), kwargs)),
    )

    container_lifecycle.down_deployment(repo)

    assert runs == []
    assert swept == [(repo, {"missing": "deployment record"})]


def test_down_refuses_an_unreadable_record_and_stops_nothing(monkeypatch, tmp_path):
    from osprey.deployment.deployment_record import DEPLOYMENT_RECORD_RELPATH
    from osprey.deployment.errors import DeploymentRecordError

    repo = _recorded_web_repo(tmp_path, None)
    (repo / DEPLOYMENT_RECORD_RELPATH).parent.mkdir(parents=True, exist_ok=True)
    (repo / DEPLOYMENT_RECORD_RELPATH).write_text("{not json", encoding="utf-8")
    runs, _ = _host_whose_setting_says_docker(monkeypatch)

    with pytest.raises(DeploymentRecordError, match=str(DEPLOYMENT_RECORD_RELPATH)) as refused:
        container_lifecycle.down_deployment(repo)

    assert "osprey reset" in str(refused.value)
    assert runs == []


def test_down_given_the_pair_stops_it_without_reading_the_record(monkeypatch, tmp_path):
    from osprey.deployment.deployment_record import DEPLOYMENT_RECORD_RELPATH

    repo = _recorded_web_repo(tmp_path, None)
    (repo / DEPLOYMENT_RECORD_RELPATH).parent.mkdir(parents=True, exist_ok=True)
    (repo / DEPLOYMENT_RECORD_RELPATH).write_text("{not json", encoding="utf-8")
    runs, probed = _host_whose_setting_says_docker(monkeypatch)

    container_lifecycle.down_deployment(repo, runtime="podman", project="planned-name")

    downs = [run for run in runs if run["cmd"][-1] == "down"]
    assert len(downs) == 2, runs
    assert [run["cmd"][0] for run in downs] == ["podman", "podman"]
    assert [run["env"]["COMPOSE_PROJECT_NAME"] for run in downs] == ["planned-name"] * 2
    assert set(probed) == {"podman"}


def _dispatcher_on_the_host(tmp_path, port):
    """A config whose repo root is ``tmp_path`` and whose dispatcher binds ``port`` on the host."""
    return {
        "project_root": str(tmp_path),
        "services": {"event_dispatcher": {"network": "host", "port": port}},
    }


def test_a_passing_port_preflight_records_the_host_network_ports(monkeypatch, tmp_path):
    from osprey.deployment import host_ports

    monkeypatch.setattr(host_ports, "_port_is_free", lambda host, port: True)
    config = _dispatcher_on_the_host(tmp_path, 19190)

    container_lifecycle._preflight_host_ports(config, [])

    assert host_ports.read_host_network_ports(tmp_path) == {
        service: frozenset(found)
        for service, found in host_ports.host_network_ports(config).items()
    }
    assert host_ports.read_host_network_ports(tmp_path)["event-dispatcher"] == {19190}


def test_a_refused_port_preflight_keeps_the_previous_host_network_ports(monkeypatch, tmp_path):
    from osprey.deployment import host_ports

    host_ports.write_host_network_ports(tmp_path, {"event-dispatcher": [19191]})
    monkeypatch.setattr(host_ports, "_port_is_free", lambda host, port: False)
    monkeypatch.setattr(host_ports, "_run_runtime_ps", lambda config=None: "")
    monkeypatch.setattr(container_lifecycle, "_report_port_conflicts", lambda conflicts: None)
    config = _dispatcher_on_the_host(tmp_path, 19190)

    with pytest.raises(RuntimeError, match="host port preflight failed"):
        container_lifecycle._preflight_host_ports(config, [])

    assert host_ports.read_host_network_ports(tmp_path) == {"event-dispatcher": {19191}}


#: A lane's certificate set as the oldest deployments minted it, under ``data/``.
_DATA_TREE_CERTS = (
    "bridge/proxy.key_secret",
    "bridge/clients/publisher.key",
    "queueserver/publisher.key_secret",
    "queueserver/proxy.key",
)


@pytest.mark.parametrize("lane_key", LANE_KEYS)
@pytest.mark.parametrize("args", [["up", "-d"], ["restart", "-d"]], ids=" ".join)
def test_a_start_on_certificates_under_the_data_tree_is_refused_and_mints_nothing(
    tmp_path: Path, lane_key: str, args: list[str]
) -> None:
    """``data/<lane>_curve/`` stops a start at verb entry; the old keys stay where they are."""
    from click.testing import CliRunner

    from osprey.cli.main import cli
    from osprey.repo_retired import RetiredRootRefused, refuse_retired_layout
    from osprey.utils.workspace import RUNTIME_DIR_RELPATH

    repo = tmp_path / "demo"
    repo.mkdir()
    (repo / "profile.yml").write_text("name: demo\n", encoding="utf-8")
    old = repo / "data" / f"{lane_key}_curve"
    for rel in _DATA_TREE_CERTS:
        (old / rel).parent.mkdir(parents=True, exist_ok=True)
        (old / rel).write_bytes(f"minted {rel}\n".encode())
    before = {
        path.relative_to(repo).as_posix(): path.read_bytes() if path.is_file() else None
        for path in sorted(repo.rglob("*"))
    }
    with pytest.raises(RetiredRootRefused) as refusal:
        refuse_retired_layout(repo)
    assert [(move.old, move.new) for move in refusal.value.layout.moves] == [
        (f"data/{lane_key}_curve", f"{RUNTIME_DIR_RELPATH}/{lane_key}_curve")
    ]

    result = CliRunner().invoke(cli, [*args, "--repo", str(repo)])

    assert result.exit_code == 1, result.output
    assert result.output.count(refusal.value.format_message()) == 1, result.output
    assert {
        path.relative_to(repo).as_posix(): path.read_bytes() if path.is_file() else None
        for path in sorted(repo.rglob("*"))
    } == before
    assert not (repo / RUNTIME_DIR_RELPATH).exists()
