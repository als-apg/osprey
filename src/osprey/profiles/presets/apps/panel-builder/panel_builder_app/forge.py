"""The forge the proposals go to: a GitLab project or a GitHub repository.

A proposal needs seven things of a forge, and :class:`Forge` is those seven:
whether a file exists on a branch, a file's bytes, one commit of several files
on a new branch, a request to merge that branch, the open requests, removing a
branch, and the account the token acts as. :class:`GitLab` and :class:`GitHub` answer them over each forge's REST
API. Standard library only: the image the application runs in carries no forge
client. ``urllib`` follows the proxy variables the deployment hands the
container.

The token is read from the container's environment by :func:`from_env` and is
sent in one header. It is in no answer, no error and no log line.
"""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

#: The variables the deployment hands the container.
KIND_ENV = "PANEL_BUILDER_FORGE"
URL_ENV = "PANEL_BUILDER_FORGE_URL"
PROJECT_ENV = "PANEL_BUILDER_PROJECT"
TOKEN_ENV = "PANEL_BUILDER_TOKEN"  # noqa: S105 -- names an environment variable, holds no secret
#: Where a deployment names the variables it hands the container.
PROFILE_ENV_KEY = "apps.panel-builder.services.panel-builder.env"
#: GitHub's own address; a GitHub Enterprise server is named with ``URL_ENV``.
GITHUB_API = "https://api.github.com"
#: One request's bound, in seconds.
TIMEOUT_S = 30.0
#: The longest refusal text of the forge that is passed on.
MAX_ERROR_CHARS = 300
#: The largest file read back from the forge.
MAX_READ_BYTES = 2 * 2**20


class ForgeNotConfigured(RuntimeError):
    """The container was handed no forge, no token or no project."""


class ForgeError(RuntimeError):
    """The forge refused a request, or did not answer.

    Attributes:
        response_code: The HTTP status, ``None`` when there was no answer.
        error_message: The forge's own words, capped.
    """

    def __init__(self, response_code: int | None, error_message: str) -> None:
        super().__init__(error_message)
        self.response_code = response_code
        self.error_message = error_message


@dataclass(frozen=True)
class OpenRequest:
    """One open request to merge a branch."""

    title: str
    web_url: str | None
    branch: str
    created_at: str | None
    #: The request's number on the forge, as its own notation counts it.
    number: int | None = None
    #: The request's description, as the forge holds it now.
    description: str = ""
    #: The forge account that opened the request.
    opened_by: str | None = None
    #: Whether the branch is in another repository than the one proposed into.
    from_fork: bool = False


class Forge(Protocol):
    """What a proposal needs of a forge."""

    #: The forge's name, for messages: ``GitLab`` or ``GitHub``.
    name: str
    #: What the forge calls a request to merge a branch.
    request_noun: str
    #: What the forge writes before a request's number: ``!`` or ``#``.
    request_mark: str

    def exists(self, path: str, ref: str) -> bool:
        """Whether the file *path* exists on the branch *ref*."""
        ...

    def read(self, path: str, ref: str) -> bytes | None:
        """The bytes of *path* on *ref*; ``None`` when there is no such file."""
        ...

    def commit(self, *, branch: str, base: str, message: str, files: Mapping[str, bytes]) -> None:
        """Create *branch* from *base* with one commit that writes *files*."""
        ...

    def open_request(self, *, branch: str, base: str, title: str, description: str) -> str:
        """Ask for *branch* to be merged into *base*; answers the request's address."""
        ...

    def open_requests(self) -> list[OpenRequest]:
        """The open requests, newest first, one page."""
        ...

    def delete_branch(self, branch: str) -> None:
        """Remove *branch*."""
        ...

    def account(self) -> str:
        """The forge account the token acts as, as :attr:`OpenRequest.opened_by` names one."""
        ...


class _Api:
    """JSON over HTTP against one base address, with the forge's headers."""

    def __init__(self, name: str, base: str, headers: Mapping[str, str], timeout_s: float) -> None:
        self._name = name
        self._base = base
        self._headers = dict(headers)
        self._timeout_s = timeout_s

    def raw(
        self,
        method: str,
        path: str,
        *,
        query: Mapping[str, str] | None = None,
        body: Any = None,
        accept: str | None = None,
        limit: int | None = None,
    ) -> bytes:
        url = self._base + path + ("?" + urllib.parse.urlencode(query) if query else "")
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(url, data=data, method=method)
        for header, value in self._headers.items():
            request.add_header(header, value)
        if accept is not None:
            request.add_header("Accept", accept)
        if data is not None:
            request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=self._timeout_s) as response:
                raw: bytes = response.read() if limit is None else response.read(limit + 1)
        except urllib.error.HTTPError as exc:
            raise ForgeError(exc.code, _refusal(exc.read())) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ForgeError(None, f"{self._name} did not answer ({type(exc).__name__})") from None
        if limit is not None and len(raw) > limit:
            raise ForgeError(None, f"{self._name} answered a file larger than {limit} bytes")
        return raw

    def call(
        self, method: str, path: str, *, query: Mapping[str, str] | None = None, body: Any = None
    ) -> Any:
        raw = self.raw(method, path, query=query, body=body)
        if not raw:
            return None
        try:
            return json.loads(raw)
        except ValueError:
            raise ForgeError(None, f"{self._name} answered something that is not JSON") from None

    def found(self, method: str, path: str, *, query: Mapping[str, str] | None = None) -> bool:
        """Whether the request is answered; a 404 is ``False``, any other refusal raises."""
        try:
            self.raw(method, path, query=query)
        except ForgeError as exc:
            if exc.response_code == 404:
                return False
            raise
        return True


def _refusal(raw: bytes) -> str:
    """The forge's ``message`` or ``error``, as one capped string."""
    try:
        body = json.loads(raw)
    except ValueError:
        return "no reason given"
    said = body.get("message", body.get("error")) if isinstance(body, dict) else None
    text = said if isinstance(said, str) else json.dumps(said)
    return text[:MAX_ERROR_CHARS]


def _text(row: Any, key: str) -> str | None:
    value = row.get(key) if isinstance(row, dict) else None
    return value if isinstance(value, str) else None


def _number(row: Any, key: str) -> int | None:
    value = row.get(key) if isinstance(row, dict) else None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _quoted(text: str) -> str:
    return urllib.parse.quote(text, safe="")


class GitLab:
    """One GitLab project, over REST v4."""

    name = "GitLab"
    request_noun = "merge request"
    request_mark = "!"

    def __init__(self, url: str, project: str, token: str, timeout_s: float = TIMEOUT_S) -> None:
        self._api = _Api(
            self.name,
            f"{url.rstrip('/')}/api/v4/projects/{_quoted(project)}",
            {"PRIVATE-TOKEN": token},
            timeout_s,
        )
        self._site = _Api(
            self.name, f"{url.rstrip('/')}/api/v4", {"PRIVATE-TOKEN": token}, timeout_s
        )

    def exists(self, path: str, ref: str) -> bool:
        return self._api.found("HEAD", f"/repository/files/{_quoted(path)}", query={"ref": ref})

    def read(self, path: str, ref: str) -> bytes | None:
        try:
            return self._api.raw(
                "GET",
                f"/repository/files/{_quoted(path)}/raw",
                query={"ref": ref},
                limit=MAX_READ_BYTES,
            )
        except ForgeError as exc:
            if exc.response_code == 404:
                return None
            raise

    def commit(self, *, branch: str, base: str, message: str, files: Mapping[str, bytes]) -> None:
        actions = []
        for path, data in files.items():
            action = {
                "action": "update" if self.exists(path, base) else "create",
                "file_path": path,
            }
            try:
                action |= {"content": data.decode("utf-8"), "encoding": "text"}
            except UnicodeDecodeError:
                action |= {"content": base64.b64encode(data).decode("ascii"), "encoding": "base64"}
            actions.append(action)
        self._api.call(
            "POST",
            "/repository/commits",
            body={
                "branch": branch,
                "start_branch": base,
                "commit_message": message,
                "actions": actions,
            },
        )

    def open_request(self, *, branch: str, base: str, title: str, description: str) -> str:
        answer = self._api.call(
            "POST",
            "/merge_requests",
            body={
                "source_branch": branch,
                "target_branch": base,
                "title": title,
                "description": description,
                "remove_source_branch": True,
            },
        )
        url = _text(answer, "web_url")
        if url is None:
            raise ForgeError(None, "GitLab opened no merge request")
        return url

    def open_requests(self) -> list[OpenRequest]:
        answer = self._api.call(
            "GET",
            "/merge_requests",
            query={"state": "opened", "order_by": "created_at", "per_page": "100"},
        )
        rows = answer if isinstance(answer, list) else []
        return [
            OpenRequest(
                title=_text(row, "title") or "",
                web_url=_text(row, "web_url"),
                branch=_text(row, "source_branch") or "",
                created_at=_text(row, "created_at"),
                number=_number(row, "iid"),
                description=_text(row, "description") or "",
                opened_by=_text(row.get("author"), "username"),
            )
            for row in rows
            if isinstance(row, dict)
        ]

    def delete_branch(self, branch: str) -> None:
        self._api.call("DELETE", f"/repository/branches/{_quoted(branch)}")

    def account(self) -> str:
        name = _text(self._site.call("GET", "/user"), "username")
        if not name:
            raise ForgeError(None, "GitLab named no account for the token")
        return name


class GitHub:
    """One GitHub repository, over the REST API.

    A commit of several files is built from the Git data routes: one blob per
    file, a tree on the base branch's tree, a commit on its head and a new
    branch reference at that commit. Nothing is written to the base branch.
    """

    name = "GitHub"
    request_noun = "pull request"
    request_mark = "#"

    def __init__(self, url: str, project: str, token: str, timeout_s: float = TIMEOUT_S) -> None:
        owner, _, repository = project.partition("/")
        if not owner or not repository or "/" in repository:
            raise ForgeNotConfigured(
                f"{PROJECT_ENV} names a GitHub repository as owner/name; it is {project!r}"
            )
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        self._repository = f"{owner}/{repository}".casefold()
        self._api = _Api(
            self.name,
            f"{url.rstrip('/')}/repos/{_quoted(owner)}/{_quoted(repository)}",
            headers,
            timeout_s,
        )
        self._site = _Api(self.name, url.rstrip("/"), headers, timeout_s)

    def _from_fork(self, head: Any) -> bool:
        """Whether a pull request's *head* is in another repository, or in none any more."""
        repository = _text(head.get("repo") if isinstance(head, dict) else None, "full_name")
        return repository is None or repository.casefold() != self._repository

    @staticmethod
    def _contents(path: str) -> str:
        return "/contents/" + urllib.parse.quote(path, safe="/")

    def exists(self, path: str, ref: str) -> bool:
        return self._api.found("HEAD", self._contents(path), query={"ref": ref})

    def read(self, path: str, ref: str) -> bytes | None:
        try:
            return self._api.raw(
                "GET",
                self._contents(path),
                query={"ref": ref},
                accept="application/vnd.github.raw+json",
                limit=MAX_READ_BYTES,
            )
        except ForgeError as exc:
            if exc.response_code == 404:
                return None
            raise

    @staticmethod
    def _sha(answer: Any, what: str) -> str:
        sha = _text(answer, "sha")
        if sha is None:
            raise ForgeError(None, f"GitHub answered no {what}")
        return sha

    def commit(self, *, branch: str, base: str, message: str, files: Mapping[str, bytes]) -> None:
        head = self._api.call("GET", f"/git/ref/heads/{urllib.parse.quote(base, safe='/')}")
        parent = self._sha(head.get("object") if isinstance(head, dict) else None, "branch head")
        parent_commit = self._api.call("GET", f"/git/commits/{parent}")
        base_tree = self._sha(
            parent_commit.get("tree") if isinstance(parent_commit, dict) else None, "tree"
        )
        entries = []
        for path, data in files.items():
            blob = self._api.call(
                "POST",
                "/git/blobs",
                body={"content": base64.b64encode(data).decode("ascii"), "encoding": "base64"},
            )
            entries.append(
                {"path": path, "mode": "100644", "type": "blob", "sha": self._sha(blob, "blob")}
            )
        tree = self._api.call("POST", "/git/trees", body={"base_tree": base_tree, "tree": entries})
        commit = self._api.call(
            "POST",
            "/git/commits",
            body={"message": message, "tree": self._sha(tree, "tree"), "parents": [parent]},
        )
        self._api.call(
            "POST",
            "/git/refs",
            body={"ref": f"refs/heads/{branch}", "sha": self._sha(commit, "commit")},
        )

    def open_request(self, *, branch: str, base: str, title: str, description: str) -> str:
        answer = self._api.call(
            "POST",
            "/pulls",
            body={"title": title, "head": branch, "base": base, "body": description},
        )
        url = _text(answer, "html_url")
        if url is None:
            raise ForgeError(None, "GitHub opened no pull request")
        return url

    def open_requests(self) -> list[OpenRequest]:
        answer = self._api.call(
            "GET",
            "/pulls",
            query={"state": "open", "sort": "created", "direction": "desc", "per_page": "100"},
        )
        rows = answer if isinstance(answer, list) else []
        return [
            OpenRequest(
                title=_text(row, "title") or "",
                web_url=_text(row, "html_url"),
                branch=_text(row.get("head"), "ref") or "",
                created_at=_text(row, "created_at"),
                number=_number(row, "number"),
                description=_text(row, "body") or "",
                opened_by=_text(row.get("user"), "login"),
                from_fork=self._from_fork(row.get("head")),
            )
            for row in rows
            if isinstance(row, dict)
        ]

    def delete_branch(self, branch: str) -> None:
        self._api.call("DELETE", f"/git/refs/heads/{urllib.parse.quote(branch, safe='/')}")

    def account(self) -> str:
        name = _text(self._site.call("GET", "/user"), "login")
        if not name:
            raise ForgeError(None, "GitHub named no account for the token")
        return name


def from_env(env: Mapping[str, str]) -> Forge:
    """The forge the container's environment names.

    Raises:
        ForgeNotConfigured: The kind, the token or the project is unset, the
            kind is neither ``gitlab`` nor ``github``, or a GitLab has no address.
    """
    kind = env.get(KIND_ENV, "").strip().lower()
    token = env.get(TOKEN_ENV, "").strip()
    project = env.get(PROJECT_ENV, "").strip()
    url = env.get(URL_ENV, "").strip()
    unset = [
        name
        for name, value in ((KIND_ENV, kind), (PROJECT_ENV, project), (TOKEN_ENV, token))
        if not value
    ]
    if unset:
        raise ForgeNotConfigured(
            f"sharing a screen is not set up on this deployment: {', '.join(unset)} "
            f"{'is' if len(unset) == 1 else 'are'} not set. Whoever runs the deployment sets "
            f"{KIND_ENV} (gitlab or github), {PROJECT_ENV} and {TOKEN_ENV} in its .env, and "
            f"{URL_ENV} for a GitLab, and names them under "
            f"{PROFILE_ENV_KEY} in profile.yml"
        )
    if kind == "github":
        return GitHub(url or GITHUB_API, project, token)
    if kind == "gitlab":
        if not url:
            raise ForgeNotConfigured(
                f"{URL_ENV} is unset: a GitLab is named by its address, such as https://gitlab.com"
            )
        return GitLab(url, project, token)
    raise ForgeNotConfigured(f"{KIND_ENV} is {kind!r}; it names gitlab or github")
