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

The live-switches service always runs in this process too, over the switch
store under the root. Only the admin's terminal is handed its own login
directory of that store and the service's address, so the admin's switches are
moved through the service as a deployment moves them; the other logins have no
store. Every login gets its own state and memory directories under the root,
and the shared login is opened by two people, each on a port of their own.

Each terminal answers under its login's mount (``/u/<login>``) as well as on
bare paths, standing in for nginx, so the printed URL, the ``?token=`` exchange
that signs the browser in and the assets the page names all work without it.
Each login's URL is printed with its one-time token, one per person for the
shared login, and written to ``serve.json`` under the root once every terminal
answers. The walk runs until interrupted, then stops every process it started.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Final

import httpx

from tests.fixtures.settings_walk import ADMIN, LOGINS, SHARED, Walk, build_walk, walk_rows
from tests.fixtures.settings_walk.harness import (
    SHARED_PEOPLE,
    declares_service,
    login_environment,
    operator_secret,
    panel_token,
)

if TYPE_CHECKING:
    from tests.interfaces.change_proposals.fakes import FakeForge

__all__ = ["SERVE_FILE", "main", "serving"]

#: The file under the root naming each login's terminal once every one answers.
SERVE_FILE: Final = "serve.json"
#: The variable the admin render's change-proposals entry reads its address from.
_SERVICE_URL_ENV: Final = "CHANGE_PROPOSALS_URL"
#: The variable the admin render's live-switches entry reads its address from.
_SWITCH_URL_ENV: Final = "LIVE_SWITCHES_URL"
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
def _service(walk: Walk, store_root: Path, forge: FakeForge | None = None) -> Iterator[str | None]:
    """The change-proposals service holding ``forge`` (a fresh fake forge
    over the walk's repository when ``None``), on loopback; its URL."""
    if not declares_service(walk.render(ADMIN)):
        yield None
        return
    from osprey.interfaces._serving import run_app_server
    from tests.fixtures.settings_walk.harness import service_app
    from tests.interfaces.change_proposals.fakes import FakeForge

    held = forge if forge is not None else FakeForge(walk.repository)
    with run_app_server(service_app(store_root, held)) as url:
        yield url


@contextmanager
def _switch_service(switch_root: Path) -> Iterator[str]:
    """The live-switches service over ``switch_root``, on loopback; its URL."""
    from osprey.interfaces._serving import run_app_server
    from tests.fixtures.settings_walk.harness import switch_service_app

    with run_app_server(switch_service_app(switch_root)) as url:
        yield url


def _mount(login: str) -> str:
    from osprey.interfaces.common_middleware import url_mount_prefix

    return url_mount_prefix(login)


def _environment(
    walk: Walk,
    login: str,
    store_root: Path,
    port: int,
    services: dict[str, str | None],
) -> dict:
    from osprey.interfaces.common_middleware import WEB_PORT_ENV
    from osprey.interfaces.live_switches import STORE_ROOT_ENV as SWITCH_STORE_ENV
    from osprey.interfaces.web_auth import OPERATOR_SECRET_ENV, PANEL_TOKEN_ENV
    from osprey.settings_changes.store import ADMINS_ENV, STORE_ROOT_ENV

    render = walk.render(login)
    # A variable the launching shell holds must not hand a login a store or a
    # directory that is not its own.
    inherited = {
        name: value
        for name, value in os.environ.items()
        if name not in (SWITCH_STORE_ENV, _SWITCH_URL_ENV, _SERVICE_URL_ENV)
    }
    env = {
        **inherited,
        "PYTHONPATH": os.pathsep.join(filter(None, [str(_REPO), os.environ.get("PYTHONPATH")])),
        "OSPREY_TERMINAL_USER": login,
        OPERATOR_SECRET_ENV: operator_secret(login),
        PANEL_TOKEN_ENV: panel_token(login),
        STORE_ROOT_ENV: str(store_root),
        ADMINS_ENV: ADMIN,
        "CONFIG_FILE": str(render / "config.yml"),
        "OSPREY_CONFIG": str(render / "config.yml"),
        # Names the session cookie by port: cookies ignore ports, so terminals
        # on one host would otherwise sign each other's browsers out.
        WEB_PORT_ENV: str(port),
        **login_environment(walk, login, walk.root),
    }
    if login == ADMIN:
        for name, url in (
            (_SERVICE_URL_ENV, services["proposals"]),
            (_SWITCH_URL_ENV, services["switches"]),
        ):
            if url is not None:
                env[name] = url
    return env


def _probe(url: str, login: str, timeout: float) -> str:
    """What one readiness probe of ``login``'s terminal got: ``"200"`` once it answers.

    ``timeout`` is all the time the start has left. The terminal computes the
    page on its event loop, so a request given up early still runs to its end
    there and the next one waits behind it: on a host that needs longer than a
    short timeout, no probe would ever be answered.
    """
    try:
        response = httpx.get(
            f"{url}/api/settings",
            headers={"x-osprey-terminal-secret": operator_secret(login)},
            timeout=timeout,
        )
    except httpx.HTTPError as exc:
        return type(exc).__name__
    return str(response.status_code)


#: How many lines of a login's log a start failure quotes.
_LOG_TAIL_LINES: Final = 40
#: How long a start failure waits for a live terminal's stack dump, in seconds.
_DUMP_WAIT_S: Final = 5.0


def _read_log(log: Path, start: int = 0) -> str:
    try:
        with log.open("rb") as stream:
            stream.seek(start)
            return stream.read().decode("utf-8", errors="replace")
    except OSError as exc:
        return f"(log unreadable: {exc})"


def _stacks(process: subprocess.Popen, log: Path) -> str:
    """Every thread's stack of a terminal that is still running, as it dumps them to its log.

    The terminal registers the dump on ``SIGUSR1`` (see ``terminal.py``); what
    it appends to its log after the signal is the dump.
    """
    if process.poll() is not None or not hasattr(signal, "SIGUSR1"):
        return ""
    start = log.stat().st_size if log.exists() else 0
    process.send_signal(signal.SIGUSR1)
    size, deadline = start, time.monotonic() + _DUMP_WAIT_S
    while time.monotonic() < deadline:
        time.sleep(0.5)
        grown = log.stat().st_size if log.exists() else 0
        if grown > start and grown == size:
            break
        size = grown
    return _read_log(log, start) or "(no dump arrived)"


def _not_started(login: str, entry: dict, why: str, probes: list[tuple[float, str]]) -> str:
    """A start failure that names what the probes got, quotes the login's log
    and, for a terminal still running, every thread's stack.

    CI keeps the launcher's output but not the walk directory, so the log is
    quoted here rather than only named.
    """
    log = Path(entry["log"])
    tail = _read_log(log).splitlines()[-_LOG_TAIL_LINES:]
    seen = ", ".join(f"{outcome} from {at:.1f} s" for at, outcome in probes) or "none"
    message = (
        f"{login}'s terminal {why}; readiness probes got: {seen}\n"
        f"--- last {_LOG_TAIL_LINES} lines of {log} ---\n" + "\n".join(tail)
    )
    stacks = _stacks(entry["process"], log)
    if stacks:
        message += f"\n--- {login}'s terminal threads, dumped on SIGUSR1 ---\n{stacks}"
    return message


#: Where the search for a free port block starts: above the default block, and
#: whole blocks below the ephemeral range.
_FIRST_BLOCK = 20_000
_LAST_BLOCK = 48_000


def _free(port: int) -> bool:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


#: A loopback address inside a config string, such as a panel's ``url``.
_LOOPBACK_ADDRESS: Final = re.compile(r"(?<=//)(localhost|127\.0\.0\.1):(\d+)")


def _shift_ports(node: object, old: int, shift: int) -> object:
    """``node`` with every port of the block at ``old`` moved by ``shift``.

    A port is a ``port`` or ``port_host`` number, or part of a loopback URL.
    A URL left behind would reach whatever deployment runs on the default
    block of this host, which refuses the walk's sign-in.
    """
    from osprey.port_layout import BLOCK_SIZE

    def moved(port: int) -> int:
        return port + shift if old <= port < old + BLOCK_SIZE else port

    if isinstance(node, dict):
        return {
            key: moved(value)
            if key in ("port", "port_host") and isinstance(value, int)
            else _shift_ports(value, old, shift)
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [_shift_ports(child, old, shift) for child in node]
    if isinstance(node, str):
        return _LOOPBACK_ADDRESS.sub(lambda m: f"{m[1]}:{moved(int(m[2]))}", node)
    return node


def _own_port_block(render: Path, taken: set[int]) -> int:
    """Give ``render`` a port block of its own, free on this host; its base.

    Every login is built from one profile, so every render names the same
    panel ports. Started side by side, the first terminal would hold them and
    every other login's panels would reach a server holding another secret,
    which refuses them as signed out. As ``deployment.port_base`` moves a
    built deployment, the render's block moves to a base no other login and
    no other server on this host holds.
    """
    import yaml

    from osprey.port_layout import BLOCK_SIZE, layout_ports, resolve_port_base

    path = render / "config.yml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    old = resolve_port_base(config)
    span = (_LAST_BLOCK - _FIRST_BLOCK) // BLOCK_SIZE
    start = os.getpid() % span
    for step in range(span):
        base = _FIRST_BLOCK + ((start + step) % span) * BLOCK_SIZE
        if base in taken or not all(_free(p) for p in set(layout_ports(base).values())):
            continue
        config = _shift_ports(config, old, base - old)
        config.setdefault("deployment", {})["port_base"] = base
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        return base
    raise RuntimeError("no free port block on this host for the walk's panels")


def _start(walk: Walk, store_root: Path, services: dict[str, str | None], stack: ExitStack) -> dict:
    """Start every login's terminal; each login's URLs, directories and log once all answer."""
    from osprey.agent_runner.project_paths import CLAUDE_CONFIG_DIR_ENV
    from osprey.interfaces.live_switches import STORE_ROOT_ENV as SWITCH_STORE_ENV
    from osprey.services.auth_sidecar.revocation import STATE_DIR_ENV

    logs = walk.root / "logs"
    logs.mkdir(exist_ok=True)
    started: dict[str, dict] = {}
    bases: set[int] = set()
    for login in LOGINS:
        bases.add(_own_port_block(walk.render(login), bases))
        port = _reserve_port(stack)
        people = (
            {person: _reserve_port(stack) for person in SHARED_PEOPLE} if login == SHARED else {}
        )
        log = (logs / f"{login}.log").open("w", encoding="utf-8")
        stack.callback(log.close)
        command = [
            sys.executable,
            "-m",
            "tests.fixtures.settings_walk.terminal",
            str(walk.render(login)),
            str(port),
        ]
        if login == ADMIN:
            command.append("--switches")
        command += [f"--person={person}={held}" for person, held in people.items()]
        env = _environment(walk, login, store_root, port, services)
        process = subprocess.Popen(
            command,
            cwd=walk.root,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        stack.callback(_stop, process)
        started[login] = {
            "process": process,
            "port": port,
            "people": people,
            "log": str(logs / f"{login}.log"),
            "live_switches_dir": env.get(SWITCH_STORE_ENV),
            "state_dir": env[STATE_DIR_ENV],
            "claude_config_dir": env[CLAUDE_CONFIG_DIR_ENV],
        }
    began = time.monotonic()
    deadline = began + _START_TIMEOUT_S
    for login, entry in started.items():
        url = f"http://127.0.0.1:{entry['port']}{_mount(login)}"
        probes: list[tuple[float, str]] = []
        while (outcome := _probe(url, login, max(deadline - time.monotonic(), 1.0))) != "200":
            if not probes or probes[-1][1] != outcome:
                probes.append((time.monotonic() - began, outcome))
            if entry["process"].poll() is not None:
                why = f"exited with {entry['process'].returncode}"
                raise RuntimeError(_not_started(login, entry, why, probes))
            if time.monotonic() > deadline:
                why = f"did not answer within {_START_TIMEOUT_S:.0f} s"
                raise RuntimeError(_not_started(login, entry, why, probes))
            time.sleep(0.5)
    return {login: _served(login, entry) for login, entry in started.items()}


def _served(login: str, entry: dict) -> dict:
    """What ``serve.json`` names for one login's terminal."""

    def door(port: int) -> dict[str, str]:
        url = f"http://127.0.0.1:{port}{_mount(login)}"
        return {"url": url, "login_url": f"{url}/?token={operator_secret(login)}"}

    return {
        **door(entry["port"]),
        "operator_secret": operator_secret(login),
        "panel_token": panel_token(login),
        "log": entry["log"],
        "live_switches_dir": entry["live_switches_dir"],
        "state_dir": entry["state_dir"],
        "claude_config_dir": entry["claude_config_dir"],
        "people": {person: door(port) for person, port in entry["people"].items()},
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


@contextmanager
def serving(walk: Walk, forge: FakeForge | None = None) -> Iterator[dict]:
    """Serve ``walk``: its services and one terminal per login, stopped on exit.

    ``forge`` is the fake forge the change-proposals service holds, for a
    caller that reads the pull requests it is handed; a fresh one over the
    walk's repository when ``None``. Yields what ``serve.json`` names, which
    is also written under the root once every terminal answers.
    """
    store_root = walk.root / "store"
    store_root.mkdir(exist_ok=True)
    (walk.root / SERVE_FILE).unlink(missing_ok=True)
    with ExitStack() as stack:
        service_url = stack.enter_context(_service(walk, store_root, forge))
        switch_root = walk.root / "live_switches"
        switch_url = stack.enter_context(_switch_service(switch_root))
        services = {"proposals": service_url, "switches": switch_url}
        logins = _start(walk, store_root, services, stack)
        served = {
            "store_root": str(store_root),
            "service_url": service_url,
            "switch_root": str(switch_root),
            "switch_service_url": switch_url,
            "logins": logins,
        }
        (walk.root / SERVE_FILE).write_text(json.dumps(served, indent=2), encoding="utf-8")
        yield served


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
    signal.signal(signal.SIGTERM, _interrupted)
    try:
        with serving(walk) as served:
            print(f"service: {served['service_url'] or 'not enabled (--no-forge)'}", flush=True)
            print(f"live switches: {served['switch_service_url']}", flush=True)
            for login, entry in served["logins"].items():
                print(f"{login}: {entry['login_url']}", flush=True)
                for person, door in entry["people"].items():
                    print(f"{login} as {person}: {door['login_url']}", flush=True)
            print("serving; Ctrl-C stops every terminal", flush=True)
            while True:
                time.sleep(3600)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
