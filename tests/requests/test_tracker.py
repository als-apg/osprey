"""The tracker client requests reach a tracker with.

Three operations — search items, open an item with labels, add a note to
it — against a GitLab project and a GitHub repository, picked from the tracker
value's form. Opening and noting return the item's URL, a search returns
``{title, url, state}`` mappings; every failure raises :class:`TrackerError`,
whose message is a short reason that never carries the token or the tracker's
response body. A local stub server plays both forges for open and note
(success, 401, 404 and a timeout); an ``httpx.MockTransport`` plays them for
search and labels, including an HTTP error.
"""

from __future__ import annotations

import http.server
import json
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest

from osprey.requests.config import TRACKER_GITHUB, TRACKER_GITLAB, Tracker
from osprey.requests.tracker import TrackerClient, TrackerError

TOKEN = "glpat-SECRET-token-value"
BODY_MARKER = "UPSTREAM-BODY-DETAIL"


@dataclass
class Stub:
    """A plain-HTTP forge stand-in and what it received."""

    url: str
    status: int = 201
    delay_s: float = 0.0
    payload: dict | None = None
    seen: list[tuple[str, str, dict[str, str], Any]] = field(default_factory=list)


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


@pytest.fixture
def stub() -> Iterator[Stub]:
    holder: dict[str, Stub] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):  # silence the test output
            pass

        def do_POST(self):
            state = holder["s"]
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            state.seen.append(("POST", self.path, dict(self.headers.items()), body))
            if state.delay_s:
                time.sleep(state.delay_s)
            if state.status >= 400:
                payload: dict = {"message": f"{BODY_MARKER} {TOKEN}"}
            elif state.payload is not None:
                payload = state.payload
            else:
                payload = _forge_reply(state.url, self.path)
            data = json.dumps(payload).encode()
            try:
                self.send_response(state.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    state = Stub(url=f"http://127.0.0.1:{httpd.server_address[1]}")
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


def _forge_reply(base: str, path: str) -> dict:
    """What GitLab or GitHub answers a successful POST with (the fields the client reads)."""
    if path.startswith("/api/v4/projects/"):
        if path.endswith("/notes"):
            return {"id": 99, "body": "noted"}
        return {"iid": 7, "web_url": f"{base}/group/sub/project/-/issues/7"}
    if path.endswith("/comments"):
        return {"id": 99, "html_url": "https://github.com/acme/widgets/issues/7#issuecomment-99"}
    return {"number": 7, "html_url": "https://github.com/acme/widgets/issues/7"}


def _gitlab(stub: Stub) -> Tracker:
    return Tracker(kind=TRACKER_GITLAB, target=f"{stub.url}/group/sub/project")


def _github() -> Tracker:
    return Tracker(kind=TRACKER_GITHUB, target="acme/widgets")


def _client(stub: Stub, forge: str, **kwargs: Any) -> TrackerClient:
    if forge == "gitlab":
        return TrackerClient(_gitlab(stub), TOKEN, **kwargs)
    return TrackerClient(_github(), TOKEN, github_api=stub.url, **kwargs)


def _assert_clean(exc: TrackerError) -> None:
    text = f"{exc} {exc.reason} {exc!r}"
    assert TOKEN not in text
    assert BODY_MARKER not in text
    assert len(exc.reason) < 120


# -- GitLab -------------------------------------------------------------------


def test_gitlab_open_item_posts_an_issue_and_returns_its_url(stub: Stub) -> None:
    with _client(stub, "gitlab") as client:
        url = client.open_item("Request: raise a limit", "carol asks for ...")
    assert url == f"{stub.url}/group/sub/project/-/issues/7"
    method, path, headers, body = stub.seen[0]
    assert (method, path) == ("POST", "/api/v4/projects/group%2Fsub%2Fproject/issues")
    assert headers["PRIVATE-TOKEN"] == TOKEN
    assert body == {"title": "Request: raise a limit", "description": "carol asks for ..."}


def test_gitlab_add_note_posts_to_the_items_notes(stub: Stub) -> None:
    item = f"{stub.url}/group/sub/project/-/issues/7"
    with _client(stub, "gitlab") as client:
        assert client.add_note(item, "Declined by alice: out of range") == item
    _, path, headers, body = stub.seen[0]
    assert path == "/api/v4/projects/group%2Fsub%2Fproject/issues/7/notes"
    assert headers["PRIVATE-TOKEN"] == TOKEN
    assert body == {"body": "Declined by alice: out of range"}


def test_gitlab_tracker_value_as_text_picks_gitlab(stub: Stub) -> None:
    with TrackerClient(f"{stub.url}/group/sub/project/", TOKEN) as client:
        client.open_item("t", "b")
    assert stub.seen[0][1].startswith("/api/v4/projects/group%2Fsub%2Fproject/")


# -- GitHub -------------------------------------------------------------------


def test_github_open_item_posts_an_issue_and_returns_its_url(stub: Stub) -> None:
    with _client(stub, "github") as client:
        url = client.open_item("Request: raise a limit", "carol asks for ...")
    assert url == "https://github.com/acme/widgets/issues/7"
    _, path, headers, body = stub.seen[0]
    assert path == "/repos/acme/widgets/issues"
    assert headers["Authorization"] == f"Bearer {TOKEN}"
    assert headers["Accept"] == "application/vnd.github+json"
    assert body == {"title": "Request: raise a limit", "body": "carol asks for ..."}


def test_github_add_note_posts_a_comment(stub: Stub) -> None:
    item = "https://github.com/acme/widgets/issues/7"
    with _client(stub, "github") as client:
        assert client.add_note(item, "Approved by alice") == item
    _, path, headers, body = stub.seen[0]
    assert path == "/repos/acme/widgets/issues/7/comments"
    assert headers["Authorization"] == f"Bearer {TOKEN}"
    assert body == {"body": "Approved by alice"}


def test_github_tracker_value_as_text_picks_github(stub: Stub) -> None:
    with TrackerClient("acme/widgets", TOKEN, github_api=stub.url) as client:
        client.open_item("t", "b")
    assert stub.seen[0][1] == "/repos/acme/widgets/issues"


# -- failures, both forges ----------------------------------------------------


@pytest.mark.parametrize("forge", ["gitlab", "github"])
@pytest.mark.parametrize(
    ("status", "needle"),
    [(401, "token"), (404, "not found"), (500, "HTTP 500")],
)
def test_error_status_raises_a_short_clean_reason(
    stub: Stub, forge: str, status: int, needle: str
) -> None:
    stub.status = status
    with _client(stub, forge) as client, pytest.raises(TrackerError) as info:
        client.open_item("t", "b")
    assert info.value.status == status
    assert needle in info.value.reason
    assert str(info.value) == info.value.reason
    _assert_clean(info.value)


@pytest.mark.parametrize("forge", ["gitlab", "github"])
def test_error_status_on_add_note(stub: Stub, forge: str) -> None:
    stub.status = 404
    item = (
        f"{stub.url}/group/sub/project/-/issues/7"
        if forge == "gitlab"
        else "https://github.com/acme/widgets/issues/7"
    )
    with _client(stub, forge) as client, pytest.raises(TrackerError) as info:
        client.add_note(item, "note")
    assert info.value.status == 404
    _assert_clean(info.value)


@pytest.mark.parametrize("forge", ["gitlab", "github"])
def test_timeout_raises_a_short_clean_reason(stub: Stub, forge: str) -> None:
    stub.delay_s = 1.0
    started = time.monotonic()
    with _client(stub, forge, timeout=0.2) as client, pytest.raises(TrackerError) as info:
        client.open_item("t", "b")
    assert time.monotonic() - started < 0.9
    assert info.value.status is None
    assert "did not answer" in info.value.reason
    _assert_clean(info.value)


def test_unreachable_tracker_raises() -> None:
    tracker = Tracker(kind=TRACKER_GITLAB, target="http://127.0.0.1:1/group/project")
    with TrackerClient(tracker, TOKEN, timeout=1.0) as client, pytest.raises(TrackerError) as info:
        client.open_item("t", "b")
    assert info.value.status is None
    _assert_clean(info.value)


@pytest.mark.parametrize("forge", ["gitlab", "github"])
def test_answer_without_an_item_url_raises(stub: Stub, forge: str) -> None:
    stub.payload = {"unexpected": True}
    with _client(stub, forge) as client, pytest.raises(TrackerError) as info:
        client.open_item("t", "b")
    _assert_clean(info.value)


# -- arguments ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("forge", "item"),
    [
        ("gitlab", "http://elsewhere.example/other/project/-/issues/7"),
        ("gitlab", "{base}/group/sub/project/-/merge_requests/7"),
        ("github", "https://github.com/other/repo/issues/7"),
        ("github", "https://github.com/acme/widgets/issues/seven"),
    ],
)
def test_add_note_refuses_an_item_of_another_tracker(stub: Stub, forge: str, item: str) -> None:
    with _client(stub, forge) as client, pytest.raises(TrackerError):
        client.add_note(item.format(base=stub.url), "note")
    assert stub.seen == []


@pytest.mark.parametrize("value", ["", "not a tracker", "ftp://host/x", "a/b/c"])
def test_unusable_tracker_value_raises(value: str) -> None:
    with pytest.raises(TrackerError):
        TrackerClient(value, TOKEN)


def test_empty_token_raises() -> None:
    with pytest.raises(TrackerError) as info:
        TrackerClient(_github(), "")
    assert "token" in info.value.reason


# -- search and labels, through a mock transport -------------------------------

GITLAB_PROJECT = "https://gitlab.example.org/group/sub/project"


@dataclass
class Mock:
    """A forge played by an ``httpx.MockTransport``, and the requests it received."""

    status: int = 200
    answer: Any = None
    seen: list[httpx.Request] = field(default_factory=list)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        if self.status >= 400:
            return httpx.Response(self.status, json={"message": f"{BODY_MARKER} {TOKEN}"})
        return httpx.Response(self.status, json=self.answer)


def _mocked(mock: Mock, forge: str) -> TrackerClient:
    client = httpx.Client(transport=httpx.MockTransport(mock.handle))
    if forge == "gitlab":
        return TrackerClient(GITLAB_PROJECT, TOKEN, client=client)
    return TrackerClient("acme/widgets", TOKEN, client=client)


GITLAB_ISSUES = [
    {
        "iid": 3,
        "title": "Raise the RF limit",
        "web_url": f"{GITLAB_PROJECT}/-/issues/3",
        "state": "opened",
        "description": "private detail",
    },
    {
        "iid": 2,
        "title": "RF archive access",
        "web_url": f"{GITLAB_PROJECT}/-/issues/2",
        "state": "closed",
    },
]

GITHUB_SEARCH = {
    "total_count": 2,
    "items": [
        {
            "number": 3,
            "title": "Raise the RF limit",
            "html_url": "https://github.com/acme/widgets/issues/3",
            "state": "open",
            "body": "private detail",
        },
        {
            "number": 2,
            "title": "RF archive access",
            "html_url": "https://github.com/acme/widgets/issues/2",
            "state": "closed",
        },
    ],
}

FOUND = [
    {"title": "Raise the RF limit", "url": "{root}/issues/3", "state": "open"},
    {"title": "RF archive access", "url": "{root}/issues/2", "state": "closed"},
]


def _found(forge: str) -> list[dict[str, str]]:
    root = f"{GITLAB_PROJECT}/-" if forge == "gitlab" else "https://github.com/acme/widgets"
    return [{**item, "url": item["url"].format(root=root)} for item in FOUND]


def test_gitlab_search_lists_matching_issues() -> None:
    mock = Mock(answer=GITLAB_ISSUES)
    with _mocked(mock, "gitlab") as client:
        assert client.search("RF  limit\n") == _found("gitlab")
    (request,) = mock.seen
    assert request.method == "GET"
    assert request.url.raw_path.startswith(b"/api/v4/projects/group%2Fsub%2Fproject/issues?")
    assert request.url.params["search"] == "RF limit"
    assert request.url.params["per_page"] == "5"
    assert request.headers["PRIVATE-TOKEN"] == TOKEN


def test_github_search_lists_matching_issues_of_this_repository() -> None:
    mock = Mock(answer=GITHUB_SEARCH)
    with _mocked(mock, "github") as client:
        assert client.search("RF limit", limit=2) == _found("github")
    (request,) = mock.seen
    assert request.method == "GET"
    assert str(request.url).startswith("https://api.github.com/search/issues?")
    assert request.url.params["q"] == "RF limit repo:acme/widgets is:issue"
    assert request.url.params["per_page"] == "2"
    assert request.headers["Authorization"] == f"Bearer {TOKEN}"


@pytest.mark.parametrize("forge", ["gitlab", "github"])
def test_search_returns_at_most_limit_items(forge: str) -> None:
    mock = Mock(answer=GITLAB_ISSUES if forge == "gitlab" else GITHUB_SEARCH)
    with _mocked(mock, forge) as client:
        assert client.search("RF", limit=1) == _found(forge)[:1]


@pytest.mark.parametrize("forge", ["gitlab", "github"])
def test_search_caps_the_page_size(forge: str) -> None:
    mock = Mock(answer=[] if forge == "gitlab" else {"items": []})
    with _mocked(mock, forge) as client:
        assert client.search("RF", limit=1000) == []
    assert mock.seen[0].url.params["per_page"] == "100"


@pytest.mark.parametrize("forge", ["gitlab", "github"])
@pytest.mark.parametrize(("text", "limit"), [("", 5), ("   \n", 5), ("RF", 0)])
def test_search_with_nothing_to_ask_calls_nothing(forge: str, text: str, limit: int) -> None:
    mock = Mock(answer=[])
    with _mocked(mock, forge) as client:
        assert client.search(text, limit=limit) == []
    assert mock.seen == []


@pytest.mark.parametrize("forge", ["gitlab", "github"])
def test_search_leaves_out_entries_without_title_or_url(forge: str) -> None:
    good = GITLAB_ISSUES[0] if forge == "gitlab" else GITHUB_SEARCH["items"][0]
    entries = [good, "junk", {"title": "no url"}, {**good, "title": None}]
    mock = Mock(answer=entries if forge == "gitlab" else {"items": entries})
    with _mocked(mock, forge) as client:
        assert client.search("RF") == _found(forge)[:1]


@pytest.mark.parametrize(
    ("forge", "answer"),
    [
        ("gitlab", {"message": "not a list"}),
        ("github", {"total_count": 0}),
        ("github", ["not", "an", "object"]),
    ],
)
def test_search_answer_of_the_wrong_shape_raises(forge: str, answer: Any) -> None:
    mock = Mock(answer=answer)
    with _mocked(mock, forge) as client, pytest.raises(TrackerError) as info:
        client.search("RF")
    _assert_clean(info.value)


@pytest.mark.parametrize("forge", ["gitlab", "github"])
@pytest.mark.parametrize(("status", "needle"), [(401, "token"), (403, ""), (500, "HTTP 500")])
def test_search_http_error_raises_a_short_clean_reason(
    forge: str, status: int, needle: str
) -> None:
    mock = Mock(status=status)
    with _mocked(mock, forge) as client, pytest.raises(TrackerError) as info:
        client.search("RF limit")
    assert info.value.status == status
    assert needle in info.value.reason
    assert str(info.value) == info.value.reason
    _assert_clean(info.value)


@pytest.mark.parametrize("forge", ["gitlab", "github"])
def test_search_transport_failure_raises_without_status(forge: str) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = httpx.Client(transport=httpx.MockTransport(refuse))
    target = GITLAB_PROJECT if forge == "gitlab" else "acme/widgets"
    with (
        TrackerClient(target, TOKEN, client=client) as tracker,
        pytest.raises(TrackerError) as info,
    ):
        tracker.search("RF")
    assert info.value.status is None
    _assert_clean(info.value)


def test_gitlab_open_item_sends_labels_as_one_comma_list() -> None:
    mock = Mock(status=201, answer={"iid": 7, "web_url": f"{GITLAB_PROJECT}/-/issues/7"})
    with _mocked(mock, "gitlab") as client:
        url = client.open_item("t", "b", labels=["request", " limits ", ""])
    assert url == f"{GITLAB_PROJECT}/-/issues/7"
    (request,) = mock.seen
    assert request.url.raw_path == b"/api/v4/projects/group%2Fsub%2Fproject/issues"
    assert json.loads(request.content) == {
        "title": "t",
        "description": "b",
        "labels": "request,limits",
    }


def test_github_open_item_sends_labels_as_a_list() -> None:
    mock = Mock(status=201, answer={"html_url": "https://github.com/acme/widgets/issues/7"})
    with _mocked(mock, "github") as client:
        url = client.open_item("t", "b", ("request", "limits"))
    assert url == "https://github.com/acme/widgets/issues/7"
    (request,) = mock.seen
    assert str(request.url) == "https://api.github.com/repos/acme/widgets/issues"
    assert json.loads(request.content) == {
        "title": "t",
        "body": "b",
        "labels": ["request", "limits"],
    }


@pytest.mark.parametrize("forge", ["gitlab", "github"])
@pytest.mark.parametrize("labels", [(), ["", "  "]])
def test_open_item_without_labels_sends_no_labels_key(forge: str, labels: Any) -> None:
    url = f"{GITLAB_PROJECT}/-/issues/7" if forge == "gitlab" else "https://x/issues/7"
    mock = Mock(status=201, answer={"web_url": url, "html_url": url})
    with _mocked(mock, forge) as client:
        client.open_item("t", "b", labels)
    assert "labels" not in json.loads(mock.seen[0].content)


@pytest.mark.parametrize("forge", ["gitlab", "github"])
def test_open_item_with_labels_http_error_raises_a_short_clean_reason(forge: str) -> None:
    mock = Mock(status=422)
    with _mocked(mock, forge) as client, pytest.raises(TrackerError) as info:
        client.open_item("t", "b", ["request"])
    assert info.value.status == 422
    _assert_clean(info.value)
