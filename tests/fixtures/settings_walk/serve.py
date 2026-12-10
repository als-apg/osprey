"""Serve the owner-walk fixture deployment for a browser.

    python -m tests.fixtures.settings_walk.serve [--root DIR] [--no-forge]

Builds the walk deployment under ``--root`` (a fresh temporary directory when
omitted; a walk already built there is reused), then starts one web terminal
process per login (the terminal login is process-wide) for the regular login,
the shared login and the admin, each on a free loopback port over one request
store under the root. With the service declared, the change-proposals service
runs in this process on loopback, holding the test fake forge, and the admin's
terminal is pointed at it. ``--no-forge`` builds the deployment without the
service and starts none.

Each login's URL is printed, with the one-time ``?token=`` that signs its
browser in, and written to ``serve.json`` under the root once every terminal
answers. The walk runs until interrupted, then stops every process it started.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Final

import httpx

from tests.fixtures.settings_walk import ADMIN, LOGINS, Walk, build_walk, walk_rows
from tests.fixtures.settings_walk.harness import declares_service, operator_secret, panel_token

__all__ = ["SERVE_FILE", "main"]

#: The file under the root naming each login's terminal once every one answers.
SERVE_FILE: Final = "serve.json"
#: The variable the admin render's change-proposals entry reads its address from.
_SERVICE_URL_ENV: Final = "CHANGE_PROPOSALS_URL"
#: How long a terminal may take to answer its first request, in seconds.
_START_TIMEOUT_S: Final = 180.0
#: The repository root, which the terminal processes import the fixture from.
_REPO: Final = Path(__file__).resolve().parents[3]


#: Where the connectors suite's port helpers live; pytest puts it on the path,
#: and a ``python -m`` run of this module puts it there itself.
_PORT_HELPERS: Final = _REPO / "packages" / "osprey-connectors" / "tests"


def _reserve_port(stack: ExitStack) -> int:
    """A loopback port held for the walk; a terminal process binds it by number."""
    if str(_PORT_HELPERS) not in sys.path:
        sys.path.append(str(_PORT_HELPERS))
    from osprey_connectors_tests._harness._ports import reserved_port

    return stack.enter_context(reserved_port())


@contextmanager
def _service(walk: Walk, store_root: Path) -> Iterator[str | None]:
    """The change-proposals service with the fake forge, on loopback; its URL."""
    if not declares_service(walk.render(ADMIN)):
        yield None
        return
    from osprey.interfaces._serving import run_app_server
    from tests.fixtures.settings_walk.harness import service_app
    from tests.interfaces.change_proposals.fakes import FakeForge

    with run_app_server(service_app(store_root, FakeForge(walk.repository))) as url:
        yield url


def _environment(walk: Walk, login: str, store_root: Path, service_url: str | None) -> dict:
    from osprey.interfaces.web_auth import OPERATOR_SECRET_ENV, PANEL_TOKEN_ENV
    from osprey.settings_changes.store import ADMINS_ENV, STORE_ROOT_ENV

    render = walk.render(login)
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, [str(_REPO), os.environ.get("PYTHONPATH")])),
        "OSPREY_TERMINAL_USER": login,
        OPERATOR_SECRET_ENV: operator_secret(login),
        PANEL_TOKEN_ENV: panel_token(login),
        STORE_ROOT_ENV: str(store_root),
        ADMINS_ENV: ADMIN,
        "CONFIG_FILE": str(render / "config.yml"),
        "OSPREY_CONFIG": str(render / "config.yml"),
    }
    if service_url is not None:
        env[_SERVICE_URL_ENV] = service_url
    return env


def _answers(url: str, login: str) -> bool:
    try:
        response = httpx.get(
            f"{url}/api/settings",
            headers={"x-osprey-terminal-secret": operator_secret(login)},
            timeout=5.0,
        )
    except httpx.HTTPError:
        return False
    return response.status_code == 200


def _start(walk: Walk, store_root: Path, service_url: str | None, stack: ExitStack) -> dict:
    """Start every login's terminal; each login's URL, port and log once all answer."""
    logs = walk.root / "logs"
    logs.mkdir(exist_ok=True)
    started: dict[str, dict] = {}
    for login in LOGINS:
        port = _reserve_port(stack)
        log = (logs / f"{login}.log").open("w", encoding="utf-8")
        stack.callback(log.close)
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "tests.fixtures.settings_walk.terminal",
                str(walk.render(login)),
                str(port),
            ],
            cwd=walk.root,
            env=_environment(walk, login, store_root, service_url),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        stack.callback(_stop, process)
        started[login] = {"process": process, "port": port, "log": str(logs / f"{login}.log")}
    deadline = time.monotonic() + _START_TIMEOUT_S
    for login, entry in started.items():
        url = f"http://127.0.0.1:{entry['port']}"
        while not _answers(url, login):
            if entry["process"].poll() is not None:
                raise RuntimeError(f"{login}'s terminal exited; see {entry['log']}")
            if time.monotonic() > deadline:
                raise RuntimeError(f"{login}'s terminal did not answer; see {entry['log']}")
            time.sleep(0.5)
    return {
        login: {
            "url": f"http://127.0.0.1:{entry['port']}",
            "login_url": f"http://127.0.0.1:{entry['port']}/?token={operator_secret(login)}",
            "operator_secret": operator_secret(login),
            "panel_token": panel_token(login),
            "log": entry["log"],
        }
        for login, entry in started.items()
    }


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _interrupted(signum: int, _frame: object) -> None:
    raise KeyboardInterrupt(signum)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, help="the walk directory (default: a new temp dir)")
    parser.add_argument(
        "--no-forge", action="store_true", help="build without the change-proposals service"
    )
    args = parser.parse_args(argv)
    root = args.root or Path(tempfile.mkdtemp(prefix="settings-walk-"))
    print(f"building the walk deployment under {root} ...", flush=True)
    walk = build_walk(root, service=not args.no_forge)
    walk_rows(walk)
    store_root = walk.root / "store"
    store_root.mkdir(exist_ok=True)
    (walk.root / SERVE_FILE).unlink(missing_ok=True)
    signal.signal(signal.SIGTERM, _interrupted)
    with ExitStack() as stack:
        try:
            service_url = stack.enter_context(_service(walk, store_root))
            logins = _start(walk, store_root, service_url, stack)
            served = {"store_root": str(store_root), "service_url": service_url, "logins": logins}
            (walk.root / SERVE_FILE).write_text(json.dumps(served, indent=2), encoding="utf-8")
            print(f"service: {service_url or 'not enabled (--no-forge)'}", flush=True)
            for login, entry in logins.items():
                print(f"{login}: {entry['login_url']}", flush=True)
            print("serving; Ctrl-C stops every terminal", flush=True)
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
