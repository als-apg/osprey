"""One walk login's web terminal, as its own process: ``python -m`` this module.

The terminal login is process-wide (``OSPREY_TERMINAL_USER``), so the launcher
starts one process per login. Everything else the terminal reads comes from the
environment the launcher hands over: the operator secret and the panel token,
the request store root and the admin list, the login's own state and memory
directories, and, for the admin, its live-switch store and where the
change-proposals and live-switches services answer.

The process stands in for the deployment's front door as well, so the URLs the
terminal hands a browser work without nginx:

* A path under the login's mount (``/u/<login>/...``) reaches the terminal with
  the mount stripped, as nginx forwards it; a bare path reaches it unchanged.
  The ``?token=`` exchange redirects into the mount, and every asset URL the
  page carries is spelled under it, so both have to answer.
* ``--switches`` makes the safety switches the walk shows switchable once the
  terminal has started, whatever the render turns on: the walk deployment runs
  no agent, so nothing would register them.
* Each ``--person NAME=PORT`` opens the login on one more port for one person,
  as a shared login is opened: every request on that port carries the person
  as the forwarded opener and the login as the forwarded account, and any such
  header the browser sent is dropped first.

Usage: ``python -m tests.fixtures.settings_walk.terminal RENDER PORT
[--switches] [--person NAME=PORT ...]``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Mapping
from typing import Any, Final

__all__ = ["WALK_SWITCHES", "front_door", "main", "register_walk_switches"]

#: The safety switches the walk shows the admin: name and label, as the
#: terminal registers them for a render that runs them, each by its check's
#: own name. The page offers a switch only under a check the build runs.
WALK_SWITCHES: Final = (
    ("code_review", "Code review"),
    ("watchdog", "Guard circumvention"),
)

#: The forwarded-identity headers a front door sets, lower-cased as ASGI carries them.
_SUBJECT: Final = b"x-osprey-auth-subject"
_ACCOUNT: Final = b"x-osprey-auth-account"


def register_walk_switches(switches: Any) -> None:
    """Make every :data:`WALK_SWITCHES` entry switchable in ``switches``."""
    for name, label in WALK_SWITCHES:
        switches.register(name, label)


def front_door(
    app: Any,
    mount: str,
    *,
    login: str = "",
    people: Mapping[int, str] | None = None,
    on_started: Callable[[], None] | None = None,
) -> Any:
    """``app`` behind a stand-in for the deployment's front door.

    Args:
        app: The terminal's ASGI app.
        mount: The login's mount (``/u/<login>``); ``""`` strips nothing.
        login: The login, forwarded as the account on a person's port.
        people: The person each extra port opens the login for, by port.
        on_started: Called once the app's startup has finished.
    """
    openers = dict(people or {})

    async def asgi(scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] == "lifespan":

            async def started(message: dict) -> None:
                if message["type"] == "lifespan.startup.complete" and on_started is not None:
                    on_started()
                await send(message)

            await app(scope, receive, started)
            return
        if scope["type"] in ("http", "websocket"):
            path = scope["path"]
            if mount and (path == mount or path.startswith(mount + "/")):
                bare = path[len(mount) :] or "/"
                scope = {**scope, "path": bare, "raw_path": bare.encode("utf-8")}
            server = scope.get("server") or ("", 0)
            person = openers.get(int(server[1] or 0))
            if person is not None:
                headers = [
                    (name, value)
                    for name, value in scope.get("headers", [])
                    if name not in (_SUBJECT, _ACCOUNT)
                ]
                headers += [(_SUBJECT, person.encode()), (_ACCOUNT, login.encode())]
                scope = {**scope, "headers": headers}
        await app(scope, receive, send)

    return asgi


def _person(text: str) -> tuple[str, int]:
    name, _, port = text.partition("=")
    if not name or not port.isdigit():
        raise argparse.ArgumentTypeError(f"expected NAME=PORT, got {text!r}")
    return name, int(port)


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description="one walk login's web terminal")
    parser.add_argument("render")
    parser.add_argument("port", type=int)
    parser.add_argument("--switches", action="store_true")
    parser.add_argument("--person", type=_person, action="append", default=[])
    args = parser.parse_args(argv)

    import faulthandler
    import os
    import signal

    # The launcher sends SIGUSR1 to a terminal that never answers and quotes
    # every thread's stack, which this writes to the log, in its failure.
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, all_threads=True)

    import uvicorn

    from osprey.interfaces._serving import listening_socket
    from osprey.interfaces.common_middleware import TERMINAL_USER_ENV, compute_url_prefix
    from osprey.interfaces.web_terminal.app import create_app
    from osprey.interfaces.web_terminal.safety_switches import switches_of

    app = create_app(project_dir=args.render, shell_command=["/bin/sh"])

    def started() -> None:
        switches = switches_of(app)
        if args.switches and switches is not None:
            register_walk_switches(switches)

    served = front_door(
        app,
        compute_url_prefix(),
        login=os.environ.get(TERMINAL_USER_ENV, "").strip(),
        people={port: name for name, port in args.person},
        on_started=started,
    )
    ports = [args.port, *(port for _, port in args.person)]
    sockets = [listening_socket("127.0.0.1", port) for port in ports]
    config = uvicorn.Config(served, host="127.0.0.1", port=args.port, log_level="warning")
    uvicorn.Server(config).run(sockets=sockets)


if __name__ == "__main__":
    main(sys.argv[1:])
