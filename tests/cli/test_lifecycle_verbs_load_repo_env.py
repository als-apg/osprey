"""``up``, ``restart`` and ``down`` load the env chain of the deployment they act on.

The root group loads the chain of the directory the command was started in.
Reading the rendered config no longer loads one as a side effect, so the verbs
that move into a deployment repository load that repository's chain themselves,
before the start or stop runs. Without it, a verb started from a subdirectory
or with ``--repo`` would expand ``${VAR}`` and mint tokens against an
environment that never saw the deployment's ``.env.shared`` or ``.env``.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from osprey.cli.main import cli

PROBE = "OSPREY_LIFECYCLE_REPO_ENV_PROBE"

pytestmark = pytest.mark.usefixtures("container_runtime_is_up")


@pytest.fixture(autouse=True)
def restored_environ(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Put ``os.environ`` back whole, since the verb under test loads a chain into it."""
    monkeypatch.delenv(PROBE, raising=False)
    saved = dict(os.environ)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A built deployment repo whose chain sets the probe in both files."""
    root = tmp_path / "deployment"
    (root / "build").mkdir(parents=True)
    (root / "build" / "config.yml").write_text("{}\n", encoding="utf-8")
    (root / ".env.shared").write_text(f"{PROBE}=from-shared\n", encoding="utf-8")
    (root / ".env").write_text(f"{PROBE}=from-local\n", encoding="utf-8")
    return root


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch, repo: Path, tmp_path: Path) -> list[tuple[str, str]]:
    """What each stubbed start or stop saw of the probe, run from outside the repo."""
    from osprey.cli import deploy_cmd, repo_resolver
    from osprey.deployment import container_lifecycle

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setattr(repo_resolver, "find_repo_root", lambda start=None: repo)
    monkeypatch.setattr(deploy_cmd, "gate_start_from_build", lambda *a, **k: None)
    monkeypatch.setattr(deploy_cmd, "ensure_repo_env", lambda *a, **k: None)
    monkeypatch.setattr(deploy_cmd, "load_project_config", lambda *a, **k: {})
    monkeypatch.setattr(
        container_lifecycle, "as_built_config_path", lambda root: repo / "build" / "config.yml"
    )
    calls: list[tuple[str, str]] = []

    def record(verb: str):
        def stub(*args: object, **kwargs: object) -> None:
            calls.append((verb, os.environ.get(PROBE, "<unset>")))

        return stub

    monkeypatch.setattr(container_lifecycle, "up_as_built", record("up"))
    monkeypatch.setattr(container_lifecycle, "restart_deployment", record("restart"))
    monkeypatch.setattr(container_lifecycle, "down_deployment", record("down"))
    return calls


@pytest.mark.parametrize("verb", ["up", "restart", "down"])
def test_the_verb_runs_with_the_deployment_chain_loaded(
    runner, repo: Path, seen: list[tuple[str, str]], verb: str
) -> None:
    result = runner.invoke(cli, [verb, "--repo", str(repo)])

    assert result.exit_code == 0, result.output
    assert seen == [(verb, "from-local")]
