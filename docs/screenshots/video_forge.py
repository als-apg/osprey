"""A stand-in forge for the recording of a proposal: one GitLab project, in memory.

The panel-builder app opens a real request on a real forge. A recording cannot
depend on one: it would need a token, and every take would leave a branch and
an open request behind. :func:`serving` runs the part of GitLab's REST API the
app calls (file lookups, one commit on a new branch, merge requests, a branch
delete) over one project held in memory, and yields the environment that
points the app's container at it. The app and its client are the shipped ones,
unchanged; only the forge at the other end of the wire is this one, and the
note under the video says so.

The server keeps what it was sent, so a storyboard can check what arrived
(:attr:`Project.requests`, :attr:`Project.branches`) instead of trusting the
screen.
"""

from __future__ import annotations

import base64
import json
import threading
import urllib.parse
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

#: The project the recording proposes into, as the panel-builder app names it.
PROJECT = "accelerator/screen-library"
BASE_BRANCH = "main"
#: Where the take's containers find the recording machine.
CONTAINER_HOST = "host.docker.internal"
#: The account every token acts as here, and so the author of every request.
ACCOUNT = "screen-proposals"
#: Not a credential: the stand-in accepts any token.
STAND_IN_TOKEN = "stand-in-forge"  # noqa: S105 -- the stand-in accepts any token

#: The menu the library starts with, so the proposal has a file to add its entry to.
NAVIGATION_PATH = "web/canopy/library/navigation.json"
NAVIGATION = [
    {
        "label": "Storage ring",
        "children": [{"screen": "library/sr/overview", "label": "Overview"}],
    }
]


@dataclass
class Project:
    """One project's state: the base branch's files, the branches and the requests."""

    files: dict[str, bytes] = field(default_factory=dict)
    branches: dict[str, dict[str, bytes]] = field(default_factory=dict)
    requests: list[dict[str, Any]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def committed(self, branch: str) -> dict[str, bytes]:
        """The files a branch's commit carried; empty when there is no such branch."""
        with self.lock:
            return dict(self.branches.get(branch, {}))

    def open_requests(self) -> list[dict[str, Any]]:
        with self.lock:
            return [dict(row) for row in self.requests]


def _handler(project: Project, address: str) -> type[BaseHTTPRequestHandler]:
    prefix = f"/api/v4/projects/{urllib.parse.quote(PROJECT, safe='')}"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            """Keep the recorder's output to its own lines."""

        def _answer(self, status: int, body: Any = None, raw: bytes | None = None) -> None:
            data = raw if raw is not None else json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def _route(self) -> tuple[str, dict[str, str]] | None:
            url = urllib.parse.urlsplit(self.path)
            if not url.path.startswith(prefix):
                return None
            query = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
            return url.path[len(prefix) :], query

        def _file(self, rest: str) -> tuple[str, bool]:
            name = rest[len("/repository/files/") :]
            raw = name.endswith("/raw")
            return urllib.parse.unquote(name[: -len("/raw")] if raw else name), raw

        def _lookup(self) -> None:
            route = self._route()
            if route is None or not route[0].startswith("/repository/files/"):
                self._answer(404, {"message": "404 Not Found"})
                return
            path, raw = self._file(route[0])
            with project.lock:
                data = project.files.get(path) if route[1].get("ref") == BASE_BRANCH else None
            if data is None:
                self._answer(404, {"message": "404 File Not Found"})
            elif raw:
                self._answer(200, raw=data)
            else:
                self._answer(200, {"file_path": path})

        def do_HEAD(self) -> None:
            self._lookup()

        def do_GET(self) -> None:
            if urllib.parse.urlsplit(self.path).path == "/api/v4/user":
                self._answer(200, {"username": ACCOUNT})
                return
            route = self._route()
            if route is not None and route[0] == "/merge_requests":
                self._answer(200, project.open_requests())
                return
            self._lookup()

        def do_POST(self) -> None:
            route = self._route()
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            if route is not None and route[0] == "/repository/commits":
                self._commit(body)
            elif route is not None and route[0] == "/merge_requests":
                self._request(body)
            else:
                self._answer(404, {"message": "404 Not Found"})

        def _commit(self, body: dict[str, Any]) -> None:
            branch = str(body.get("branch") or "")
            files = {}
            for action in body.get("actions") or []:
                content = str(action.get("content") or "")
                files[str(action.get("file_path"))] = (
                    base64.b64decode(content)
                    if action.get("encoding") == "base64"
                    else content.encode("utf-8")
                )
            with project.lock:
                if not branch or branch == BASE_BRANCH or branch in project.branches:
                    self._answer(400, {"message": "A branch of that name already exists"})
                    return
                project.branches[branch] = files
            self._answer(201, {"id": "0" * 40})

        def _request(self, body: dict[str, Any]) -> None:
            branch = str(body.get("source_branch") or "")
            with project.lock:
                if branch not in project.branches:
                    self._answer(400, {"message": "The source branch does not exist"})
                    return
                if any(row["source_branch"] == branch for row in project.requests):
                    self._answer(409, {"message": ["Another open merge request exists"]})
                    return
                number = len(project.requests) + 1
                row = {
                    "iid": number,
                    "title": str(body.get("title") or ""),
                    "description": str(body.get("description") or ""),
                    "source_branch": branch,
                    "target_branch": str(body.get("target_branch") or ""),
                    "created_at": datetime.now(UTC).isoformat(),
                    "author": {"username": ACCOUNT},
                    "web_url": f"{address}/{PROJECT}/-/merge_requests/{number}",
                }
                project.requests.append(row)
            self._answer(201, row)

        def do_DELETE(self) -> None:
            route = self._route()
            if route is None or not route[0].startswith("/repository/branches/"):
                self._answer(404, {"message": "404 Not Found"})
                return
            branch = urllib.parse.unquote(route[0][len("/repository/branches/") :])
            with project.lock:
                project.branches.pop(branch, None)
            self._answer(204, raw=b"")

    return Handler


@dataclass(frozen=True)
class Serving:
    """A running stand-in: its project, and the environment that points the app at it."""

    project: Project
    environment: dict[str, str]


#: The stand-ins running now, newest last; a storyboard reads the newest.
_RUNNING: list[Serving] = []


def current() -> Serving:
    """The stand-in the take in progress proposes into."""
    if not _RUNNING:
        raise RuntimeError("no stand-in forge is running")
    return _RUNNING[-1]


@contextmanager
def environment() -> Iterator[dict[str, str]]:
    """A video's ``environment``: the stand-in for one take, as the variables naming it."""
    with serving() as stand_in:
        yield stand_in.environment


@contextmanager
def serving(host: str = CONTAINER_HOST) -> Iterator[Serving]:
    """Run the stand-in on a free port until the block exits.

    Args:
        host: The name the app's container reaches this machine by.
    """
    project = Project(
        files={NAVIGATION_PATH: (json.dumps(NAVIGATION, indent=2) + "\n").encode("utf-8")}
    )
    server = ThreadingHTTPServer(("0.0.0.0", 0), BaseHTTPRequestHandler)
    address = f"http://{host}:{server.server_address[1]}"
    server.RequestHandlerClass = _handler(project, address)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    stand_in = Serving(
        project=project,
        environment={
            "PANEL_BUILDER_FORGE": "gitlab",
            "PANEL_BUILDER_FORGE_URL": address,
            "PANEL_BUILDER_PROJECT": PROJECT,
            "PANEL_BUILDER_TOKEN": STAND_IN_TOKEN,
        },
    )
    _RUNNING.append(stand_in)
    try:
        yield stand_in
    finally:
        _RUNNING.remove(stand_in)
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
