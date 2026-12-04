"""The forge client the record service prepares limit changes with.

Four operations on the repository ``requests.changes.repository`` names —
read a file at the default branch's tip, branch plus one commit, open a pull
or merge request, close it with a note — against a GitLab project and a GitHub
repository, picked from the value's form. A local stub server keeps a small
repository per forge (branches, commits, files, requests) and answers in each
forge's API shape, so idempotent repeats are checked against real state.

Every failure raises :class:`ForgeError`, whose reason never carries the
token or the forge's response body. The client never writes to the default
branch.
"""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import threading
import time
import urllib.parse
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import pytest

from osprey.requests.config import TRACKER_GITHUB, TRACKER_GITLAB, MirrorTracker
from osprey.requests.forge import (
    CLOSED,
    WAS_CLOSED,
    WAS_MERGED,
    ForgeClient,
    ForgeError,
)

TOKEN = "glpat-SECRET-token-value"
BODY_MARKER = "UPSTREAM-BODY-DETAIL"
PATH = "facility/limits.yaml"
ORIGINAL = "# limits\nSR:QF1:SP:\n  min_value: -5.0\n  max_value: 5.0\n"
EDITED = "# limits\nSR:QF1:SP:\n  min_value: -5.0\n  max_value: 6.5\n"
BRANCH = "requests/r-abc123"
GITLAB_PROJECT = "/api/v4/projects/group%2Fmachine"
GITHUB_REPO = "/repos/acme/machine"


def _blob(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


@dataclass
class Repo:
    """One stubbed repository: commits as path-to-text maps, branches and requests."""

    commits: dict[str, dict[str, str]] = field(default_factory=dict)
    branches: dict[str, str] = field(default_factory=dict)
    requests: list[dict[str, Any]] = field(default_factory=list)

    def commit(self, files: dict[str, str]) -> str:
        sha = hashlib.sha1(json.dumps([len(self.commits), files]).encode()).hexdigest()
        self.commits[sha] = dict(files)
        return sha

    def resolve(self, ref: str) -> dict[str, str] | None:
        if ref in self.branches:
            return self.commits[self.branches[ref]]
        return self.commits.get(ref)


@dataclass
class Stub:
    """A plain-HTTP forge stand-in, what it holds, and what it received."""

    url: str
    kind: str = "gitlab"
    repo: Repo = field(default_factory=Repo)
    status: int | None = None
    delay_s: float = 0.0
    #: A branch create that finds the branch made meanwhile, holding this
    #: text in the limits file, and answers with ``race_status``.
    race: str | None = None
    race_status: int = 422
    seen: list[tuple[str, str, Any]] = field(default_factory=list)

    @property
    def writes(self) -> list[tuple[str, str, Any]]:
        return [entry for entry in self.seen if entry[0] != "GET"]


@pytest.fixture(autouse=True)
def _no_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)


def _b64(text: str) -> str:
    # GitHub wraps its base64 at 60 columns; the client must accept that.
    raw = base64.b64encode(text.encode()).decode()
    return "\n".join(raw[i : i + 60] for i in range(0, len(raw), 60))


def _lose_race(state: Stub, branch: str, start: str) -> tuple[int, Any] | None:
    if state.race is None:
        return None
    files = dict(state.repo.commits[start], **{PATH: state.race})
    state.repo.branches[branch] = state.repo.commit(files)
    return state.race_status, {"message": "branch exists"}


def _route_github(state: Stub, method: str, path: str, query: dict, body: Any) -> tuple[int, Any]:
    repo = state.repo
    if not path.startswith(GITHUB_REPO):
        return 404, {}
    rest = path[len(GITHUB_REPO) :]
    if method == "GET" and rest == "":
        return 200, {"default_branch": "main", "full_name": "acme/machine"}
    if method == "GET" and rest.startswith("/git/ref/heads/"):
        name = urllib.parse.unquote(rest[len("/git/ref/heads/") :])
        if name not in repo.branches:
            return 404, {"message": "Not Found"}
        return 200, {"ref": f"refs/heads/{name}", "object": {"sha": repo.branches[name]}}
    if method == "POST" and rest == "/git/refs":
        name = body["ref"].removeprefix("refs/heads/")
        lost = _lose_race(state, name, body["sha"])
        if lost is not None:
            return lost
        if name in repo.branches:
            return 422, {"message": "Reference already exists"}
        repo.branches[name] = body["sha"]
        return 201, {"ref": body["ref"], "object": {"sha": body["sha"]}}
    if rest.startswith("/contents/"):
        file_path = urllib.parse.unquote(rest[len("/contents/") :])
        if method == "GET":
            files = repo.resolve(query.get("ref", "main"))
            if files is None or file_path not in files:
                return 404, {"message": "Not Found"}
            text = files[file_path]
            return 200, {
                "type": "file",
                "encoding": "base64",
                "content": _b64(text),
                "sha": _blob(text),
                "path": file_path,
            }
        if method == "PUT":
            branch = body["branch"]
            files = dict(repo.resolve(branch) or {})
            if files.get(file_path) is not None and _blob(files[file_path]) != body.get("sha"):
                return 409, {"message": "sha does not match"}
            files[file_path] = base64.b64decode(body["content"]).decode()
            repo.branches[branch] = repo.commit(files)
            return 200, {"commit": {"sha": repo.branches[branch]}}
    if rest == "/pulls" and method == "GET":
        owner, _, branch = query["head"].partition(":")
        assert owner == "acme"
        return 200, [
            {"number": r["number"], "html_url": r["url"], "state": "open"}
            for r in repo.requests
            if r["branch"] == branch and r["state"] == "open" and query.get("state") == "open"
        ]
    if rest == "/pulls" and method == "POST":
        number = len(repo.requests) + 1
        url = f"https://github.com/acme/machine/pull/{number}"
        repo.requests.append(
            {"number": number, "url": url, "branch": body["head"], "state": "open", **body}
        )
        return 201, {"number": number, "html_url": url}
    if rest.startswith("/pulls/"):
        found = repo.requests[int(rest.split("/")[2]) - 1]
        if method == "GET":
            return 200, {
                "state": "closed" if found["state"] != "open" else "open",
                "merged": found["state"] == "merged",
                "html_url": found["url"],
            }
        if method == "PATCH":
            found["state"] = body["state"]
            return 200, {"state": found["state"]}
    if rest.startswith("/issues/") and rest.endswith("/comments") and method == "POST":
        repo.requests[int(rest.split("/")[2]) - 1].setdefault("notes", []).append(body["body"])
        return 201, {"id": 1}
    return 404, {"message": "no such route"}


def _route_gitlab(state: Stub, method: str, path: str, query: dict, body: Any) -> tuple[int, Any]:
    repo = state.repo
    if not path.startswith(GITLAB_PROJECT):
        return 404, {}
    rest = path[len(GITLAB_PROJECT) :]
    if method == "GET" and rest == "":
        return 200, {"default_branch": "main", "path_with_namespace": "group/machine"}
    if method == "GET" and rest.startswith("/repository/branches/"):
        name = urllib.parse.unquote(rest[len("/repository/branches/") :])
        if name not in repo.branches:
            return 404, {"message": "404 Branch Not Found"}
        return 200, {"name": name, "commit": {"id": repo.branches[name]}}
    if method == "GET" and rest.startswith("/repository/files/"):
        file_path = urllib.parse.unquote(rest[len("/repository/files/") :])
        files = repo.resolve(query["ref"])
        if files is None or file_path not in files:
            return 404, {"message": "404 File Not Found"}
        text = files[file_path]
        return 200, {
            "file_path": file_path,
            "encoding": "base64",
            "content": base64.b64encode(text.encode()).decode(),
            "blob_id": _blob(text),
            "last_commit_id": f"last-{_blob(text)[:8]}",
        }
    if method == "POST" and rest == "/repository/commits":
        branch = body["branch"]
        start = body.get("start_sha")
        if start is not None:
            lost = _lose_race(state, branch, start)
            if lost is not None:
                return lost
            if branch in repo.branches:
                return 400, {"message": f"A branch called '{branch}' already exists"}
            files = dict(repo.commits[start])
        else:
            if branch not in repo.branches:
                return 400, {
                    "message": "You can only create or edit files when you are on a branch"
                }
            files = dict(repo.resolve(branch) or {})
        for action in body["actions"]:
            assert action["action"] == "update"
            files[action["file_path"]] = action["content"]
        repo.branches[branch] = repo.commit(files)
        return 201, {"id": repo.branches[branch]}
    if rest == "/merge_requests" and method == "GET":
        return 200, [
            {"iid": r["number"], "web_url": r["url"], "state": "opened"}
            for r in repo.requests
            if r["branch"] == query.get("source_branch")
            and r["state"] == "opened"
            and query.get("state") == "opened"
        ]
    if rest == "/merge_requests" and method == "POST":
        number = len(repo.requests) + 1
        url = f"{state.url}/group/machine/-/merge_requests/{number}"
        repo.requests.append(
            {
                "number": number,
                "url": url,
                "branch": body["source_branch"],
                "state": "opened",
                **body,
            }
        )
        return 201, {"iid": number, "web_url": url}
    if rest.startswith("/merge_requests/"):
        parts = rest.split("/")
        found = repo.requests[int(parts[2]) - 1]
        if len(parts) == 4 and parts[3] == "notes" and method == "POST":
            found.setdefault("notes", []).append(body["body"])
            return 201, {"id": 1}
        if method == "GET":
            return 200, {"iid": found["number"], "state": found["state"], "web_url": found["url"]}
        if method == "PUT" and body.get("state_event") == "close":
            found["state"] = "closed"
            return 200, {"state": "closed"}
    return 404, {"message": "no such route"}


@pytest.fixture
def stub() -> Iterator[Stub]:
    holder: dict[str, Stub] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):  # silence the test output
            pass

        def _handle(self) -> None:
            state = holder["s"]
            split = urllib.parse.urlsplit(self.path)
            query = dict(urllib.parse.parse_qsl(split.query))
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length)) if length else None
            state.seen.append((self.command, self.path, body))
            assert self.headers.get("PRIVATE-TOKEN") == TOKEN or (
                self.headers.get("Authorization") == f"Bearer {TOKEN}"
            )
            if state.delay_s:
                time.sleep(state.delay_s)
            if state.status is not None:
                status, payload = state.status, {"message": f"{BODY_MARKER} {TOKEN}"}
            else:
                route = _route_gitlab if state.kind == "gitlab" else _route_github
                status, payload = route(state, self.command, split.path, query, body)
                if status >= 400:
                    payload = {"message": f"{BODY_MARKER} {payload.get('message')} {TOKEN}"}
            data = json.dumps(payload).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        do_GET = do_POST = do_PUT = do_PATCH = _handle

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    state = Stub(url=f"http://127.0.0.1:{httpd.server_address[1]}")
    state.repo.branches["main"] = state.repo.commit({PATH: ORIGINAL, "README.md": "machine\n"})
    holder["s"] = state
    thread = threading.Thread(
        target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    thread.start()
    try:
        yield state
    finally:
        httpd.shutdown()
        httpd.server_close()


FORGES = ["gitlab", "github"]


def _client(stub: Stub, forge: str, **kwargs: Any) -> ForgeClient:
    stub.kind = forge
    if forge == "gitlab":
        project = MirrorTracker(kind=TRACKER_GITLAB, target=f"{stub.url}/group/machine")
        return ForgeClient(project, TOKEN, **kwargs)
    project = MirrorTracker(kind=TRACKER_GITHUB, target="acme/machine")
    return ForgeClient(project, TOKEN, github_api=stub.url, **kwargs)


def _assert_clean(exc: ForgeError) -> None:
    text = f"{exc} {exc.reason} {exc!r}"
    assert TOKEN not in text
    assert BODY_MARKER not in text
    assert len(exc.reason) < 120


def _prepare(client: ForgeClient) -> bool:
    base = client.read_file(PATH)
    return client.commit_file(BRANCH, base, EDITED, "Raise SR:QF1:SP max_value to 6.5")


# -- read ---------------------------------------------------------------------


@pytest.mark.parametrize("forge", FORGES)
def test_read_file_returns_the_text_at_the_default_branch_tip(stub: Stub, forge: str) -> None:
    with _client(stub, forge) as client:
        found = client.read_file(PATH)
    assert found.text == ORIGINAL
    assert found.path == PATH
    assert found.default_branch == "main"
    assert found.commit == stub.repo.branches["main"]
    assert found.blob == _blob(ORIGINAL)
    if forge == "gitlab":
        assert found.last_commit == f"last-{_blob(ORIGINAL)[:8]}"
        assert stub.seen[-1][1] == (
            f"{GITLAB_PROJECT}/repository/files/facility%2Flimits.yaml?ref={found.commit}"
        )
    else:
        assert found.last_commit is None
        assert stub.seen[-1][1] == f"{GITHUB_REPO}/contents/facility/limits.yaml?ref={found.commit}"
    assert stub.writes == []


@pytest.mark.parametrize("forge", FORGES)
def test_reading_a_missing_file_raises(stub: Stub, forge: str) -> None:
    with _client(stub, forge) as client, pytest.raises(ForgeError) as info:
        client.read_file("facility/absent.yaml")
    assert "facility/absent.yaml" in info.value.reason
    _assert_clean(info.value)


# -- branch and commit --------------------------------------------------------


@pytest.mark.parametrize("forge", FORGES)
def test_commit_file_creates_the_branch_with_one_commit(stub: Stub, forge: str) -> None:
    main_before = stub.repo.branches["main"]
    with _client(stub, forge) as client:
        assert _prepare(client) is True

    assert stub.repo.branches["main"] == main_before
    assert stub.repo.resolve(BRANCH)[PATH] == EDITED
    assert stub.repo.resolve(BRANCH)["README.md"] == "machine\n"
    if forge == "gitlab":
        assert len(stub.writes) == 1
        method, path, body = stub.writes[0]
        assert (method, path) == ("POST", f"{GITLAB_PROJECT}/repository/commits")
        assert body == {
            "branch": BRANCH,
            "commit_message": "Raise SR:QF1:SP max_value to 6.5",
            "start_sha": main_before,
            "actions": [
                {
                    "action": "update",
                    "file_path": PATH,
                    "content": EDITED,
                    "last_commit_id": f"last-{_blob(ORIGINAL)[:8]}",
                }
            ],
        }
    else:
        assert [(m, p) for m, p, _ in stub.writes] == [
            ("POST", f"{GITHUB_REPO}/git/refs"),
            ("PUT", f"{GITHUB_REPO}/contents/facility/limits.yaml"),
        ]
        assert stub.writes[0][2] == {"ref": f"refs/heads/{BRANCH}", "sha": main_before}
        put = stub.writes[1][2]
        assert put["branch"] == BRANCH
        assert put["sha"] == _blob(ORIGINAL)
        assert put["message"] == "Raise SR:QF1:SP max_value to 6.5"
        assert base64.b64decode(put["content"]).decode() == EDITED


@pytest.mark.parametrize("forge", FORGES)
def test_commit_file_again_makes_no_second_commit(stub: Stub, forge: str) -> None:
    with _client(stub, forge) as client:
        _prepare(client)
        writes = len(stub.writes)
        tip = stub.repo.branches[BRANCH]
        assert _prepare(client) is False
    assert len(stub.writes) == writes
    assert stub.repo.branches[BRANCH] == tip


@pytest.mark.parametrize("forge", FORGES)
def test_a_branch_with_other_content_is_refused(stub: Stub, forge: str) -> None:
    other = dict(stub.repo.commits[stub.repo.branches["main"]], **{PATH: "something else\n"})
    stub.repo.branches[BRANCH] = stub.repo.commit(other)
    tip = stub.repo.branches[BRANCH]
    with _client(stub, forge) as client, pytest.raises(ForgeError) as info:
        _prepare(client)
    assert BRANCH in info.value.reason
    assert "exists" in info.value.reason
    _assert_clean(info.value)
    assert stub.writes == []
    assert stub.repo.branches[BRANCH] == tip


@pytest.mark.parametrize("forge", FORGES)
def test_a_branch_left_without_its_commit_gets_it(stub: Stub, forge: str) -> None:
    """A branch an earlier attempt made, whose commit never landed, is finished."""
    stub.repo.branches[BRANCH] = stub.repo.branches["main"]
    with _client(stub, forge) as client:
        assert _prepare(client) is True
    assert stub.repo.resolve(BRANCH)[PATH] == EDITED
    assert stub.repo.resolve("main")[PATH] == ORIGINAL
    assert len(stub.writes) == 1
    if forge == "gitlab":
        assert "start_sha" not in stub.writes[0][2]


RACE_STATUSES = [("github", 409), ("github", 422), ("gitlab", 400), ("gitlab", 409)]


@pytest.mark.parametrize(("forge", "status"), RACE_STATUSES)
def test_a_branch_made_meanwhile_with_the_edit_is_kept(stub: Stub, forge: str, status: int) -> None:
    """A refused create is answered by reading the branch, not by the status."""
    stub.race, stub.race_status = EDITED, status
    with _client(stub, forge) as client:
        assert _prepare(client) is False
        tip = stub.repo.branches[BRANCH]
        stub.race = None
        assert _prepare(client) is False
    assert stub.repo.resolve(BRANCH)[PATH] == EDITED
    assert stub.repo.branches[BRANCH] == tip
    assert not any("force" in (body or {}) for _, _, body in stub.writes)


@pytest.mark.parametrize(("forge", "status"), RACE_STATUSES)
def test_a_branch_made_meanwhile_without_the_edit_gets_it(
    stub: Stub, forge: str, status: int
) -> None:
    stub.race, stub.race_status = ORIGINAL, status
    with _client(stub, forge) as client:
        assert _prepare(client) is True
    assert stub.repo.resolve(BRANCH)[PATH] == EDITED
    assert stub.repo.resolve("main")[PATH] == ORIGINAL
    if forge == "gitlab":
        assert "start_sha" not in stub.writes[-1][2]


@pytest.mark.parametrize(("forge", "status"), RACE_STATUSES)
def test_a_branch_made_meanwhile_with_other_content_is_refused(
    stub: Stub, forge: str, status: int
) -> None:
    stub.race, stub.race_status = "something else\n", status
    with _client(stub, forge) as client, pytest.raises(ForgeError) as info:
        _prepare(client)
    assert "exists" in info.value.reason
    _assert_clean(info.value)
    assert stub.repo.resolve(BRANCH)[PATH] == "something else\n"


@pytest.mark.parametrize("forge", FORGES)
def test_the_default_branch_is_never_written(stub: Stub, forge: str) -> None:
    main_before = stub.repo.branches["main"]
    with _client(stub, forge) as client:
        base = client.read_file(PATH)
        with pytest.raises(ForgeError) as commit:
            client.commit_file("main", base, EDITED, "message")
        with pytest.raises(ForgeError) as opened:
            client.open_change("main", "title", "body")
    for info in (commit, opened):
        assert "default branch" in info.value.reason
        _assert_clean(info.value)
    assert stub.writes == []
    assert stub.repo.branches["main"] == main_before


@pytest.mark.parametrize("forge", FORGES)
@pytest.mark.parametrize("branch", ["", " requests/x", "refs/heads/x", "-x", "a/../b"])
def test_a_branch_name_that_is_not_one_is_refused(stub: Stub, forge: str, branch: str) -> None:
    with _client(stub, forge) as client:
        base = client.read_file(PATH)
        with pytest.raises(ForgeError):
            client.commit_file(branch, base, EDITED, "message")
    assert stub.writes == []


# -- open ---------------------------------------------------------------------


@pytest.mark.parametrize("forge", FORGES)
def test_open_change_opens_one_request_to_the_default_branch(stub: Stub, forge: str) -> None:
    with _client(stub, forge) as client:
        _prepare(client)
        url = client.open_change(BRANCH, "Raise SR:QF1:SP max to 6.5", "carol asks ...")
    [opened] = stub.repo.requests
    assert url == opened["url"]
    assert opened["title"] == "Raise SR:QF1:SP max to 6.5"
    if forge == "gitlab":
        assert url == f"{stub.url}/group/machine/-/merge_requests/1"
        assert opened["source_branch"] == BRANCH
        assert opened["target_branch"] == "main"
        assert opened["description"] == "carol asks ..."
    else:
        assert url == "https://github.com/acme/machine/pull/1"
        assert opened["head"] == BRANCH
        assert opened["base"] == "main"
        assert opened["body"] == "carol asks ..."


@pytest.mark.parametrize("forge", FORGES)
def test_open_change_again_returns_the_open_request(stub: Stub, forge: str) -> None:
    with _client(stub, forge) as client:
        _prepare(client)
        first = client.open_change(BRANCH, "t", "b")
        writes = len(stub.writes)
        again = client.open_change(BRANCH, "t", "b")
    assert again == first
    assert len(stub.repo.requests) == 1
    assert len(stub.writes) == writes


# -- close --------------------------------------------------------------------


@pytest.mark.parametrize("forge", FORGES)
def test_close_change_closes_with_the_note_and_keeps_the_branch(stub: Stub, forge: str) -> None:
    with _client(stub, forge) as client:
        _prepare(client)
        url = client.open_change(BRANCH, "t", "b")
        assert client.close_change(url, "Declined by alice: out of range") == CLOSED
    [request] = stub.repo.requests
    assert request["state"] == "closed"
    assert request["notes"] == ["Declined by alice: out of range"]
    assert BRANCH in stub.repo.branches
    assert not [m for m, _, _ in stub.writes if m == "DELETE"]


@pytest.mark.parametrize("forge", FORGES)
def test_closing_a_closed_request_reports_it_and_posts_nothing(stub: Stub, forge: str) -> None:
    with _client(stub, forge) as client:
        _prepare(client)
        url = client.open_change(BRANCH, "t", "b")
        client.close_change(url, "withdrawn")
        writes = len(stub.writes)
        assert client.close_change(url, "withdrawn") == WAS_CLOSED
    assert len(stub.writes) == writes
    assert stub.repo.requests[0]["notes"] == ["withdrawn"]


@pytest.mark.parametrize("forge", FORGES)
def test_closing_a_merged_request_reports_it_and_posts_nothing(stub: Stub, forge: str) -> None:
    with _client(stub, forge) as client:
        _prepare(client)
        url = client.open_change(BRANCH, "t", "b")
        stub.repo.requests[0]["state"] = "merged"
        writes = len(stub.writes)
        assert client.close_change(url, "declined") == WAS_MERGED
    assert len(stub.writes) == writes
    assert "notes" not in stub.repo.requests[0]


@pytest.mark.parametrize(
    ("forge", "url"),
    [
        ("gitlab", "http://elsewhere.example/group/machine/-/merge_requests/1"),
        ("gitlab", "{base}/group/machine/-/issues/1"),
        ("github", "https://github.com/other/repo/pull/1"),
        ("github", "https://github.com/acme/machine/issues/1"),
    ],
)
def test_close_change_refuses_a_request_of_another_repository(
    stub: Stub, forge: str, url: str
) -> None:
    with _client(stub, forge) as client, pytest.raises(ForgeError) as info:
        client.close_change(url.format(base=stub.url), "note")
    _assert_clean(info.value)
    assert stub.seen == []


# -- failures, both forges ----------------------------------------------------


@pytest.mark.parametrize("forge", FORGES)
@pytest.mark.parametrize(
    ("status", "needle"),
    [(401, "token"), (403, "token"), (404, "not found"), (500, "HTTP 500")],
)
def test_error_status_raises_a_short_clean_reason(
    stub: Stub, forge: str, status: int, needle: str
) -> None:
    stub.status = status
    with _client(stub, forge) as client, pytest.raises(ForgeError) as info:
        client.read_file(PATH)
    assert info.value.status == status
    assert needle in info.value.reason
    assert str(info.value) == info.value.reason
    _assert_clean(info.value)


@pytest.mark.parametrize("forge", FORGES)
@pytest.mark.parametrize("operation", ["commit", "open", "close"])
def test_a_refused_write_raises_a_clean_reason(stub: Stub, forge: str, operation: str) -> None:
    with _client(stub, forge) as client:
        base = client.read_file(PATH)
        if operation == "close":
            _prepare(client)
            url = client.open_change(BRANCH, "t", "b")
        stub.status = 401
        with pytest.raises(ForgeError) as info:
            if operation == "commit":
                client.commit_file(BRANCH, base, EDITED, "message")
            elif operation == "open":
                client.open_change(BRANCH, "t", "b")
            else:
                client.close_change(url, "note")
    assert info.value.status == 401
    _assert_clean(info.value)


@pytest.mark.parametrize("forge", FORGES)
def test_timeout_raises_a_short_clean_reason(stub: Stub, forge: str) -> None:
    stub.delay_s = 1.0
    started = time.monotonic()
    with _client(stub, forge, timeout=0.2) as client, pytest.raises(ForgeError) as info:
        client.read_file(PATH)
    assert time.monotonic() - started < 0.9
    assert info.value.status is None
    assert "did not answer" in info.value.reason
    _assert_clean(info.value)


def test_unreachable_forge_raises() -> None:
    project = MirrorTracker(kind=TRACKER_GITLAB, target="http://127.0.0.1:1/group/machine")
    with ForgeClient(project, TOKEN, timeout=1.0) as client, pytest.raises(ForgeError) as info:
        client.read_file(PATH)
    assert info.value.status is None
    _assert_clean(info.value)


# -- arguments ----------------------------------------------------------------


@pytest.mark.parametrize("value", ["", "not a repository", "ftp://host/x", "a/b/c"])
def test_unusable_repository_value_raises(value: str) -> None:
    with pytest.raises(ForgeError):
        ForgeClient(value, TOKEN)


def test_repository_value_as_text_picks_the_forge(stub: Stub) -> None:
    stub.kind = "gitlab"
    with ForgeClient(f"{stub.url}/group/machine/", TOKEN) as client:
        assert client.read_file(PATH).text == ORIGINAL
    stub.kind = "github"
    with ForgeClient("acme/machine", TOKEN, github_api=stub.url) as client:
        assert client.read_file(PATH).text == ORIGINAL


def test_empty_token_raises_and_the_environment_is_not_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", TOKEN)
    monkeypatch.setenv("GITLAB_TOKEN", TOKEN)
    with pytest.raises(ForgeError) as info:
        ForgeClient("acme/machine", "")
    assert "token" in info.value.reason
