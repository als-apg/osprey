"""Run the model solver.

``python -m osprey.services.model_solver [--host 127.0.0.1] [--port <port>]
[--render-root /] [--max-children 2] [--max-deadline-s 300]``

Serves until stopped; stopping it (``SIGTERM``, ``Ctrl-C``) kills every solve
still running. Once bound it prints one line naming its URL to stderr,
so a supervisor that asked for port ``0`` learns the port it got.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import signal
import sys
from typing import Any

from osprey.port_layout import default_port
from osprey.services.model_solver import SERVICE_KEY

#: The render root when ``--render-root`` is not given.
RENDER_ROOT_ENV_VAR = "MODEL_SOLVER_RENDER_ROOT"


def _parser() -> argparse.ArgumentParser:
    from osprey.services.model_solver.server import DEFAULT_MAX_CHILDREN, DEFAULT_MAX_DEADLINE_S

    parser = argparse.ArgumentParser(
        prog="python -m osprey.services.model_solver",
        description="Answer model response requests on the engine image.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="the address to bind")
    parser.add_argument(
        "--port",
        type=int,
        default=default_port(SERVICE_KEY),
        help="the port to bind; 0 takes a free one (default: the layout's model_solver slot)",
    )
    parser.add_argument(
        "--render-root",
        default=os.environ.get(RENDER_ROOT_ENV_VAR, "/"),
        help=f"the render holding data/simulator (default: ${RENDER_ROOT_ENV_VAR}, else /)",
    )
    parser.add_argument(
        "--max-children",
        type=int,
        default=DEFAULT_MAX_CHILDREN,
        help=f"how many solves run at once (default: {DEFAULT_MAX_CHILDREN})",
    )
    parser.add_argument(
        "--max-deadline-s",
        type=float,
        default=DEFAULT_MAX_DEADLINE_S,
        help=(
            "the longest deadline_s a request may ask for; a longer one is refused "
            f"(default: {DEFAULT_MAX_DEADLINE_S:g})"
        ),
    )
    return parser


def _stop(_signum: int, _frame: Any) -> None:
    raise SystemExit(0)


def main(argv: list[str] | None = None) -> None:
    """Bind the server and serve until stopped."""
    from osprey.services.model_solver.server import create_server

    parser = _parser()
    args = parser.parse_args(argv)
    if args.max_children < 1:
        parser.error("--max-children must be at least 1")
    if not math.isfinite(args.max_deadline_s) or args.max_deadline_s <= 0:
        parser.error("--max-deadline-s must be a positive number of seconds")
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    server = create_server(
        args.host,
        args.port,
        render_root=args.render_root,
        max_children=args.max_children,
        max_deadline_s=args.max_deadline_s,
    )
    signal.signal(signal.SIGTERM, _stop)
    port = server.server_address[1]
    print(f"model_solver listening on http://{args.host}:{port}", file=sys.stderr, flush=True)  # noqa: T201 -- the ready line a supervisor reads
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        # Closing the server kills and reaps every child still solving.
        server.server_close()


if __name__ == "__main__":
    main()
