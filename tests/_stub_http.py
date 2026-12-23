"""A stub HTTP server that runs in a process of its own, for hook tests.

Hooks reach the web terminal and the bridges over loopback with a timeout of one or two
seconds, and on a timeout they drop what the server would have answered. A stub served
from a thread of the pytest worker shares that worker's interpreter lock, and the worker
can hold it for as long as the hook waits: a full garbage collection over a late xdist
worker's heap took 2.3 s on CI. The hook then reads as one that dropped its output. A
stub in its own process answers whatever the worker is doing.

The test and the stub share a state directory. ``routes.json`` maps a request path to
the answer, read on every request so a test may change it while the stub runs, with the
``*`` entry answering any path not listed. Every request is appended to
``requests.jsonl`` before the answer is written, so a hook process that got its answer
has been recorded.

stdlib only: this file is also the stub's ``__main__``.
"""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

#: The answer for a path no route names, unless the test routes ``*``.
NOT_FOUND: dict[str, Any] = {"status": 404, "body": {"detail": "not found"}}

_ROUTES = "routes.json"
_REQUESTS = "requests.jsonl"


@dataclass(frozen=True)
class Request:
    """One request the stub received."""

    method: str
    path: str
    headers: dict[str, str]
    raw: bytes

    def json(self) -> Any:
        """The body decoded as JSON."""
        return json.loads(self.raw)


class StubServer:
    """A stub HTTP server in a child process, on an ephemeral loopback port.

    Args:
        state_dir: An empty directory the test and the stub share.
        routes: Initial routes, as for :meth:`route`, by path.
    """

    def __init__(self, state_dir: Path, routes: dict[str, Any] | None = None) -> None:
        self._dir = Path(state_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._routes: dict[str, dict[str, Any]] = {}
        for path, body in (routes or {}).items():
            self.route(path, body)
        self._write_routes()
        self._proc = subprocess.Popen(
            [sys.executable, "-I", __file__, str(self._dir)],
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            assert self._proc.stdout is not None
            self.port = int(self._proc.stdout.readline())
        except ValueError:
            self.close()
            raise RuntimeError("the stub server did not report its port") from None
        self.url = f"http://127.0.0.1:{self.port}"

    def route(self, path: str, body: Any = None, *, status: int = 200) -> None:
        """Answer *path* (``*`` for any other) with *status* and *body*.

        *body* ``bytes`` is written raw, ``None`` writes an empty body, and anything
        else is written as JSON.
        """
        if isinstance(body, bytes):
            answer = {"status": status, "raw": base64.b64encode(body).decode()}
        else:
            answer = {"status": status, "body": body}
        self._routes[path] = answer
        if hasattr(self, "_proc"):
            self._write_routes()

    def requests(self) -> list[Request]:
        """Every request received so far, in arrival order."""
        log = self._dir / _REQUESTS
        if not log.exists():
            return []
        return [
            Request(
                method=entry["method"],
                path=entry["path"],
                headers=entry["headers"],
                raw=base64.b64decode(entry["raw"]),
            )
            for entry in map(json.loads, log.read_text().splitlines())
        ]

    def close(self) -> None:
        """Stop the stub process."""
        self._proc.kill()
        self._proc.wait()
        if self._proc.stdout is not None:
            self._proc.stdout.close()

    def _write_routes(self) -> None:
        staged = self._dir / (_ROUTES + ".tmp")
        staged.write_text(json.dumps(self._routes))
        staged.replace(self._dir / _ROUTES)


@contextmanager
def serving(routes: dict[str, Any] | None = None) -> Iterator[StubServer]:
    """Run a :class:`StubServer` with *routes* for the ``with`` block."""
    with tempfile.TemporaryDirectory(prefix="stub-http-") as state_dir:
        server = StubServer(Path(state_dir), routes)
        try:
            yield server
        finally:
            server.close()


def _serve(state_dir: Path) -> None:
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _answer(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            entry = {
                "method": self.command,
                "path": self.path,
                "headers": dict(self.headers.items()),
                "raw": base64.b64encode(raw).decode(),
            }
            with lock, open(state_dir / _REQUESTS, "a", encoding="utf-8") as log:
                log.write(json.dumps(entry) + "\n")
            routes = json.loads((state_dir / _ROUTES).read_text())
            answer = routes.get(self.path) or routes.get("*") or NOT_FOUND
            if "raw" in answer:
                body = base64.b64decode(answer["raw"])
            elif answer["body"] is None:
                body = b""
            else:
                body = json.dumps(answer["body"]).encode()
            self.send_response(answer["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = _answer

        def log_message(self, *_args: Any) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    print(server.server_address[1], flush=True)
    server.serve_forever()


if __name__ == "__main__":
    _serve(Path(sys.argv[1]))
