"""``osprey web`` refuses a repo that needs ``osprey upgrade`` and leaves its build alone.

The server brings ``build/`` up to date as it starts, so the launch passes the
upgrade gate before it changes directory, loads ``.env`` or touches anything.
``osprey web stop`` and ``osprey web sessions clear`` act on a server that may
be running already, so they go on working on such a repo.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner

import osprey.interfaces.web_terminal as web_terminal
from osprey.cli.main import cli
from osprey.cli.web_cmd import LOG_FILE, PID_FILE
from osprey.upgrade.gate import UpgradeRefused, refuse_pending_upgrade
from osprey.upgrade.stamp import DEPLOYMENT_STAMP
from osprey.utils.workspace import IMAGE_DIR_NAME
from osprey_connectors.workspace import (
    BUILD_DIR_NAME,
    DEFAULT_AGENT_DATA_BASE_DIR,
    rendered_config_path,
)
from tests._builds import BuiltProject, copy_build, run_build
from tests.fixtures.lifecycle_repo import preserved_environ

pytestmark = [pytest.mark.slow]

REFUSED = "needs upgrading before this release reads it"

#: A variable only the repo's ``.env`` sets.
FROM_DOTENV = "WEB_GATE_TEST_FROM_DOTENV"


@pytest.fixture(autouse=True)
def _own_process_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """No deployment named by the shell, and nothing a launch publishes left behind."""
    cwd = Path.cwd()
    monkeypatch.setattr(
        "osprey.utils.shell_resolver.resolve_shell_command", lambda command: f"/abs/{command}"
    )
    with preserved_environ():
        for key in ("OSPREY_CONFIG", "OSPREY_PROJECT", "OSPREY_WEB_PORT"):
            os.environ.pop(key, None)
        yield
    os.chdir(cwd)


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """What each launch hands the web server, which is not started."""
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(web_terminal, "run_web", lambda **kwargs: calls.append(kwargs))
    return calls


@pytest.fixture
def old(tmp_path: Path, built_demo: BuiltProject) -> Path:
    """A built deployment in the layout before the first regroup, with a rule the site added."""
    repo = copy_build(built_demo.repo, tmp_path)
    (repo / DEPLOYMENT_STAMP).unlink()
    (repo / "agent" / "rules").rename(repo / "rules")
    with (repo / BUILD_DIR_NAME / "CLAUDE.md").open("a", encoding="utf-8") as instructions:
        instructions.write("\n- Site rule: never open the shutter.\n")
    with (repo / ".env").open("a", encoding="utf-8") as env:
        env.write(f"\n{FROM_DOTENV}=1\n")
    with pytest.raises(UpgradeRefused):
        refuse_pending_upgrade(repo)
    return repo


def _bytes_under(directory: Path) -> dict[str, bytes | None]:
    """Every path under *directory*; files with their bytes."""
    return {
        path.relative_to(directory).as_posix(): path.read_bytes() if path.is_file() else None
        for path in directory.rglob("*")
    }


def test_web_refuses_an_old_repo_before_it_touches_anything(
    old: Path, tmp_path: Path, served: list[dict[str, Any]]
) -> None:
    """Run from elsewhere: ``osprey`` itself loads the ``.env`` of the directory it runs in."""
    before = _bytes_under(old / BUILD_DIR_NAME)
    elsewhere = tmp_path.resolve() / "elsewhere"
    elsewhere.mkdir()
    os.chdir(elsewhere)

    result = CliRunner().invoke(cli, ["web", "--skip-preflight", "--port", "0", "--repo", str(old)])

    assert result.exit_code == 1, result.output
    assert result.output.count(REFUSED) == 1, result.output
    assert f"run `cd {old} && osprey upgrade`" in result.output, result.output
    assert served == []
    assert Path.cwd() == elsewhere
    assert "OSPREY_CONFIG" not in os.environ
    assert FROM_DOTENV not in os.environ
    assert _bytes_under(old / BUILD_DIR_NAME) == before


def test_web_starts_from_the_tree_an_image_holds(
    tmp_path: Path, built_demo: BuiltProject, served: list[dict[str, Any]]
) -> None:
    """The container's launch: no ``.git``, and stamps the facility's ignore file names."""
    repo = copy_build(built_demo.repo, tmp_path)
    (repo / ".dockerignore").write_text(".osprey\n**/.osprey-format\n", encoding="utf-8")
    built = run_build(repo)
    assert built.exit_code == 0, built.output
    contexts = sorted((repo / BUILD_DIR_NAME / IMAGE_DIR_NAME).iterdir())
    assert contexts, built.output

    for context in contexts:
        container = tmp_path / "container" / context.name
        shutil.copytree(context, container)
        os.chdir(container)

        result = CliRunner().invoke(cli, ["web", "--skip-preflight", "--port", "0"])

        assert result.exit_code == 0, result.output
        assert "osprey upgrade" not in result.output, result.output
        assert served.pop()["project_dir"] == str(container.resolve() / BUILD_DIR_NAME)
        assert served == []


def test_web_stop_ends_the_server_of_an_old_repo(old: Path) -> None:
    server = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True
    )
    try:
        for file, text in ((PID_FILE, str(server.pid)), (LOG_FILE, "some log")):
            (old / file).parent.mkdir(parents=True, exist_ok=True)
            (old / file).write_text(text, encoding="utf-8")

        result = CliRunner().invoke(cli, ["web", "stop", "--repo", str(old)])

        assert result.exit_code == 0, result.output
        assert f"Stopped web terminal (PID {server.pid})." in result.output
        assert server.wait(timeout=10) == -signal.SIGTERM
        assert not (old / PID_FILE).exists()
    finally:
        server.kill()
        server.wait()


def test_web_sessions_clear_drops_the_sessions_of_an_old_repo(
    old: Path, reserve_port: Callable[[], int]
) -> None:
    port = reserve_port()
    config_path = rendered_config_path(old)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["web_terminal"] = {"host": "127.0.0.1", "port": port}
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    store = old / DEFAULT_AGENT_DATA_BASE_DIR / "web_terminal" / f"sessions-{port}.json"
    store.parent.mkdir(parents=True, exist_ok=True)
    sessions = {f"{index:064x}": time.time() + 3600 for index in range(2)}
    store.write_text(json.dumps({"v": 1, "sessions": sessions}), encoding="utf-8")

    result = CliRunner().invoke(cli, ["web", "sessions", "clear", "--repo", str(old)])

    assert result.exit_code == 0, result.output
    assert "Dropped 2 persisted session(s)." in " ".join(result.output.split())
    assert not store.exists()
