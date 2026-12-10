"""One walk login's web terminal, as its own process: ``python -m`` this module.

The terminal login is process-wide (``OSPREY_TERMINAL_USER``), so the launcher
starts one process per login. Everything else the terminal reads comes from the
environment the launcher hands over: the operator secret and the panel token,
the request store root and the admin list, and, for the admin, where the
change-proposals service answers.

Usage: ``python -m tests.fixtures.settings_walk.terminal RENDER PORT``.
"""

from __future__ import annotations

import sys


def main(argv: list[str]) -> None:
    import uvicorn

    from osprey.interfaces.web_terminal.app import create_app

    render, port = argv
    app = create_app(project_dir=render, shell_command=["/bin/sh"])
    uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=int(port), log_level="warning")).run()


if __name__ == "__main__":
    main(sys.argv[1:])
