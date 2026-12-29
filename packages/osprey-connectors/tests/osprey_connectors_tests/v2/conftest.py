"""A web service on the loopback, for the readers that reach one."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


@dataclass
class Web:
    """Answers every request with *status*, *headers* and *body*, and records it.

    ``routes`` is the body of a path that answers with its own.
    ``missing`` are paths it answers HTTP 404.
    ``turns`` are bodies it answers with first, each once.
    ``cut`` is how many bytes of the body it announces and does not send.
    ``release`` is set for it to answer at all; clear it for one that hangs.
    """

    url: str = ""
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)
    body: bytes = b"{}"
    routes: dict[str, bytes] = field(default_factory=dict)
    missing: set[str] = field(default_factory=set)
    turns: list[bytes] = field(default_factory=list)
    cut: int = 0
    release: threading.Event = field(default_factory=threading.Event)
    asked: list[tuple[str, str, dict[str, str], bytes]] = field(default_factory=list)

    def answer(self, reply: object) -> None:
        self.body = json.dumps(reply).encode()


@pytest.fixture
def web() -> Iterator[Web]:
    state = Web()
    state.release.set()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            sent = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            headers = {name.lower(): value for name, value in self.headers.items()}
            state.asked.append((self.command, self.path, headers, sent))
            state.release.wait(30)
            path = self.path.partition("?")[0]
            self.send_response(404 if path in state.missing else state.status)
            for name, value in state.headers.items():
                self.send_header(name, value)
            body = state.routes.get(path, state.body)
            if state.turns:
                body = state.turns.pop(0)
            self.send_header("Content-Length", str(len(body) + state.cut))
            self.end_headers()
            self.wfile.write(body)

        do_POST = do_GET

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    state.url = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    yield state
    state.release.set()
    server.shutdown()
    server.server_close()
    thread.join()
