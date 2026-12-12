"""Render-only e2e for the dispatch stack's compose generation (no Docker, no token).

Sits between the unit tier (which renders the dispatch templates in isolation via
direct ``jinja2 template.render(**config)``, and mocks ``prepare_compose_files``
wholesale in the deploy CLI tests) and the full-Docker dispatch lanes
(``test_dispatch_deploy.py`` / ``test_dispatch_overlay_visibility.py``, gated on a
running daemon + ``ALS_APG_API_KEY``). Neither tier ever drives the REAL
``osprey build`` render pipeline — profile resolution, config render,
project-metadata injection, per-service ``setup_build_dir`` + ``render_template``
— end to end on a dispatch-enabled deployment repo.

This does exactly that: a real ``osprey init`` + ``osprey build`` pair against a
deployment repo whose profile adds the ``dispatch:`` block, so the build's own
``_inject_dispatch`` step stages the bundled event_dispatcher/dispatch_worker
templates and registers both in ``deployed_services``. ``build`` renders files and
never containers, and needs no provider token, so this runs in any CI lane.

It pins the render-time wiring the deployed stack depends on and that only the
Docker lanes otherwise exercise:

  * both service ``container_name``s are project-namespaced (two OSPREY
    deployments can run on one host without colliding);
  * the worker's ``image`` defaults to the project image ``<project>:local``;
  * the worker's ``env_file`` is the generated allow-list ``.env.dispatch-worker``
    plus its agent-record login and never a member of the deployment's env chain,
    whether or not the repo has a ``.env``; the build writes that file at mode
    0600 with the LLM key the non-root worker needs;
  * both tokens fail closed (``${...}`` with no ``:-`` default);
  * a multi-worker / shared-workspace config renders one service + volume per
    worker with the documented names.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from osprey.deployment.dispatch_worker_env import DISPATCH_WORKER_ENV_FILENAME
from osprey_connectors.dotenv import ENV_CHAIN_FILENAMES
from tests.e2e._deploy_support import find_osprey_console_script, format_failure, run_command
from tests.e2e.profile_edits import set_pairs

pytestmark = pytest.mark.model_free

#: The deployment repo's directory name IS the deployment's name, and the name
#: the compose templates namespace every container by.
PROJECT_NAME = "e2e-dispatch-render"

#: The provider key the local ``.env`` carries; the generated worker file must hold it.
PROVIDER_KEY = "sk-e2e-render-provider"

INIT_TIMEOUT_SEC = 300
BUILD_TIMEOUT_SEC = 300


def _init_dispatch_repo(
    root: Path,
    *,
    with_env: bool = True,
    worker_count: int = 1,
    workspace_mode: str = "isolated",
) -> Path:
    """Init + build a deployment repo that deploys the dispatch services.

    A deployment repo is one directory marked by ``profile.yml`` at its root, so
    the fixture material here is a profile: ``hello-world`` declares no dispatch
    of its own, and the edit states the ``dispatch:`` block that makes the
    build's ``_inject_dispatch`` step copy the bundled
    event_dispatcher/dispatch_worker compose templates in and register both in
    ``deployed_services``. No container image is ever built.

    Returns the repo root; the render is at ``<repo>/build``.
    """
    osprey_bin = find_osprey_console_script()
    repo = root / PROJECT_NAME

    edits = {
        "dispatch": {
            "triggers": "tutorial_triggers.yml",
            "worker_count": worker_count,
            "workspace_mode": workspace_mode,
        }
    }

    init = run_command(
        [
            str(osprey_bin),
            "init",
            str(repo),
            "--preset",
            "hello-world",
            "--no-git",
            *set_pairs(edits),
        ],
        cwd=root,
        timeout=INIT_TIMEOUT_SEC,
    )
    assert init.returncode == 0, format_failure("osprey init", init)

    # Decided BEFORE the build, because the build derives the worker's env file
    # from the chain, and `osprey init` seeds a .env only when the shell exports
    # a provider key — which would make this knob depend on the runner's
    # environment.
    env_path = repo / ".env"
    if with_env:
        env_path.write_text(
            f"EVENT_DISPATCHER_TOKEN=x\nDISPATCH_WORKER_TOKEN=y\nANTHROPIC_API_KEY={PROVIDER_KEY}\n",
            encoding="utf-8",
        )
    elif env_path.exists():
        env_path.unlink()

    build = run_command(
        [str(osprey_bin), "build", "--repo", str(repo), "--skip-deps", "--skip-lifecycle"],
        cwd=root,
        timeout=BUILD_TIMEOUT_SEC,
    )
    assert build.returncode == 0, format_failure("osprey build", build)
    return repo


def _worker_env_files(worker: str) -> list[str]:
    """The entries of the worker's ``env_file:`` list, in order."""
    lines = worker.splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == "env_file:")
    indent = len(lines[start]) - len(lines[start].lstrip())
    entries: list[str] = []
    for line in lines[start + 1 :]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if len(line) - len(line.lstrip()) <= indent or not stripped.startswith("- "):
            break
        entries.append(stripped[2:])
    return entries


def _assert_worker_reads_only_its_own_files(worker: str) -> None:
    """The worker's env is the generated allow-list and its login, nothing else."""
    entries = _worker_env_files(worker)
    assert entries == [
        DISPATCH_WORKER_ENV_FILENAME,
        ".env.agent-record.login.dispatch-worker-1",
    ], entries
    assert not {Path(e).name for e in entries} & set(ENV_CHAIN_FILENAMES), entries
    # No chain member is rendered anywhere in the worker's compose, so neither
    # file can reach the worker by another key.
    assert not [line for line in worker.splitlines() if line.strip().startswith("- ./.env")]


def _rendered(repo: Path, service: str) -> str:
    path = repo / "build" / "services" / service / "docker-compose.yml"
    assert path.is_file(), f"{service} compose file was not rendered at {path}"
    return path.read_text(encoding="utf-8")


@pytest.fixture
def dispatch_repo(tmp_path: Path) -> Callable[..., Path]:
    """Factory: init + build a dispatch-enabled deployment repo with the given knobs."""

    def _make(**kwargs: object) -> Path:
        sub = tmp_path / f"case-{len(list(tmp_path.iterdir()))}"
        sub.mkdir()
        return _init_dispatch_repo(sub, **kwargs)  # type: ignore[arg-type]

    return _make


def test_build_renders_dispatch_wiring(dispatch_repo: Callable[..., Path]) -> None:
    """`osprey build` renders both dispatch services with the deployed-stack
    wiring: project-namespaced container names, project-image worker default, the
    provider-auth env_file block, and fail-closed tokens.
    """
    repo = dispatch_repo(with_env=True)

    worker = _rendered(repo, "dispatch_worker")
    dispatcher = _rendered(repo, "event_dispatcher")

    # container_name is host-global — both must be namespaced by project so two
    # deployments can coexist on one host.
    assert f"container_name: {PROJECT_NAME}-dispatch-worker-1" in worker
    assert f"container_name: {PROJECT_NAME}-event-dispatcher" in dispatcher

    # The worker runs the project image; its default resolves to <project>:local.
    assert f"${{OSPREY_WORKER_IMAGE:-{PROJECT_NAME}:local}}" in worker
    # The dispatcher builds its own project-prefixed dispatch image.
    assert f"${{OSPREY_DISPATCH_IMAGE:-{PROJECT_NAME}-dispatch:local}}" in dispatcher

    # The worker never reads the env chain: the agent it runs can read whatever
    # its container is handed, and the chain holds every secret of the
    # deployment. Its env is the generated allow-list plus its login.
    _assert_worker_reads_only_its_own_files(worker)

    # The build wrote that file, owner-only, with the provider key the worker's
    # agent authenticates with and the worker's own token.
    generated = repo / DISPATCH_WORKER_ENV_FILENAME
    assert generated.is_file(), f"build did not write {generated}"
    assert generated.stat().st_mode & 0o777 == 0o600, oct(generated.stat().st_mode)
    written = generated.read_text(encoding="utf-8").splitlines()
    assert f"ANTHROPIC_API_KEY={PROVIDER_KEY}" in written, written
    assert "DISPATCH_WORKER_TOKEN=y" in written, written

    # Both tokens fail closed — no ":-" default that would boot with a guessable
    # secret instead of refusing.
    assert "DISPATCH_WORKER_TOKEN: ${DISPATCH_WORKER_TOKEN}" in worker
    assert "EVENT_DISPATCHER_TOKEN: ${EVENT_DISPATCHER_TOKEN}" in dispatcher
    assert "${DISPATCH_WORKER_TOKEN:-" not in worker
    assert "${EVENT_DISPATCHER_TOKEN:-" not in dispatcher


def test_build_without_a_local_env_still_hands_the_worker_only_its_own_files(
    dispatch_repo: Callable[..., Path],
) -> None:
    """Without the repo's ``.env`` the worker's env files are unchanged.

    The chain is reduced to ``.env.shared`` (``osprey init`` writes it), but the
    worker never lists a chain member either way: its ``env_file`` is still the
    generated allow-list and its login, and no chain line renders.
    """
    repo = dispatch_repo(with_env=False)

    worker = _rendered(repo, "dispatch_worker")
    _assert_worker_reads_only_its_own_files(worker)
    assert (repo / DISPATCH_WORKER_ENV_FILENAME).is_file()
    # The rest of the worker wiring is unaffected by the .env's absence.
    assert f"container_name: {PROJECT_NAME}-dispatch-worker-1" in worker


def test_build_multi_worker_shared_workspace(
    dispatch_repo: Callable[..., Path],
) -> None:
    """A multi-worker, shared-workspace config renders one service per worker and a
    single shared workspace volume (isolated mode would render one volume each).
    """
    repo = dispatch_repo(with_env=True, worker_count=2, workspace_mode="shared")

    worker = _rendered(repo, "dispatch_worker")
    assert f"container_name: {PROJECT_NAME}-dispatch-worker-1" in worker
    assert f"container_name: {PROJECT_NAME}-dispatch-worker-2" in worker
    # Shared mode: one un-suffixed workspace volume both workers mount, not the
    # per-worker dispatch_workspace_1 / _2 of isolated mode.
    assert "dispatch_workspace:" in worker
    assert "dispatch_workspace_1:" not in worker
