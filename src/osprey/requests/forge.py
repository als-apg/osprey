"""The forges the record service calls, and the client it prepares limit changes with.

Two pieces. :class:`ForgeConnection` is one GitHub repository or GitLab
project and the token to call it with: the project's API root, the headers,
the timeout and the mapping of a failure to a short reason. The tracker mirror
(:mod:`osprey.requests.tracker`) and :class:`ForgeClient` both build on it.
The forge is picked from the value's form (see :mod:`osprey.requests.config`):
``owner/name`` is a GitHub repository, an ``http(s)`` project URL is a GitLab
project, gitlab.com or self-hosted.

:class:`ForgeClient` works on the repository named by
``requests.changes.repository``. Four operations:

* :meth:`~ForgeClient.read_file` reads a file at the tip of the default
  branch and returns its text with the commit and blob it was read at;
* :meth:`~ForgeClient.commit_file` creates a branch from that commit with one
  commit replacing that file. A branch that already holds the text is left
  alone; one that holds other changes to the file is refused;
* :meth:`~ForgeClient.open_change` opens a pull request (GitHub) or merge
  request (GitLab) from the branch to the default branch, or returns the one
  already open;
* :meth:`~ForgeClient.close_change` closes it with a note and deletes
  nothing. One already closed or merged is left as it is.

The client never writes to the default branch: a commit to it is refused
before any call is made.

Every failure raises :class:`ForgeError`, whose message is a short reason for
an operator to read. It never carries the token or the forge's response body:
a refusal's body can echo what was posted. The token is an argument, never
read from the environment here. Proxy variables are honoured, as for every
outbound call the deployment makes.
"""

from __future__ import annotations

import base64
import binascii
import re
import urllib.parse
from dataclasses import dataclass
from typing import Any, ClassVar, Self

import httpx

from osprey.requests.config import TRACKER_GITLAB, MirrorTracker, _parse_tracker

#: Seconds an operation waits for the forge before it gives up.
DEFAULT_TIMEOUT_S = 10.0

#: The GitHub REST API root.
GITHUB_API = "https://api.github.com"

_GITHUB_API_VERSION = "2022-11-28"

#: What :meth:`ForgeClient.close_change` reports.
CLOSED = "closed"
WAS_CLOSED = "was_closed"
WAS_MERGED = "was_merged"

#: The trailing number of a pull or merge request URL, before any fragment or query.
_GITHUB_PULL_RE = re.compile(r"/pull/(\d+)/?(?:[?#].*)?$")
_GITLAB_MERGE_RE = re.compile(r"/merge_requests/(\d+)/?(?:[?#].*)?$")


class ForgeError(Exception):
    """A forge call failed.

    Attributes:
        reason: A short reason, free of the token and the response body.
        status: The HTTP status the forge answered, or ``None`` when it gave
            no answer (unreachable, timed out) or the call was never made.
    """

    def __init__(self, reason: str, *, status: int | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.status = status


class ForgeConnection:
    """One GitHub repository or GitLab project, and the token to call it with.

    Args:
        project: The repository or project, parsed or as the config text.
        token: The token to authenticate with.
        timeout: Seconds to wait for the forge on each call.
        github_api: The GitHub API root; only tests and GitHub Enterprise
            change it.
        client: An ``httpx.Client`` to use instead of one this connection
            opens (and therefore does not close).

    Raises:
        ForgeError: The value is not a repository, or the token is empty
            (as the subclass's error type).
    """

    #: The error type every failure raises.
    error: ClassVar[type[ForgeError]] = ForgeError
    #: What the project is to its user, in messages: "the tracker", "the repository".
    noun: ClassVar[str] = "forge"
    #: What a 404 may be missing besides the project.
    missing: ClassVar[str] = "the item"

    def __init__(
        self,
        project: MirrorTracker | str,
        token: str,
        *,
        timeout: float = DEFAULT_TIMEOUT_S,
        github_api: str = GITHUB_API,
        client: httpx.Client | None = None,
    ) -> None:
        if isinstance(project, str):
            parsed = _parse_tracker(project.strip()) if project.strip() else None
            if parsed is None:
                raise self.error(f"the {self.noun} value is neither owner/name nor a project URL")
            project = parsed
        if not token:
            raise self.error(f"no {self.noun} token is set")
        self.project = project
        self._token = token
        self._timeout = timeout
        self._github_api = github_api.rstrip("/")
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client(timeout=timeout)

    # ------------------------------------------------------------------ lifecycle

    def close(self) -> None:
        """Release the HTTP client this connection opened. Idempotent."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ------------------------------------------------------------------ forge shapes

    @property
    def gitlab(self) -> bool:
        """Whether the project is on GitLab (else GitHub)."""
        return self.project.kind == TRACKER_GITLAB

    def _gitlab_project(self) -> str:
        scheme, _, rest = self.project.target.partition("://")
        host, _, path = rest.partition("/")
        return f"{scheme}://{host}/api/v4/projects/{urllib.parse.quote(path, safe='')}"

    def _github_repo(self) -> str:
        return f"{self._github_api}/repos/{self.project.target}"

    def _headers(self) -> dict[str, str]:
        if self.gitlab:
            return {"PRIVATE-TOKEN": self._token}
        return {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": _GITHUB_API_VERSION,
        }

    def _number(
        self, url: str, pattern: re.Pattern[str], what: str, *, label: str = "the URL"
    ) -> str:
        """The number *pattern* captures at the end of *url*, one of this project's *what*.

        GitLab URLs sit under ``<project>/-``; GitHub URLs under
        ``/<owner>/<name>``, on any host.
        """
        match = pattern.search(url)
        if match is not None:
            head = url[: match.start()]
            if self.gitlab:
                ok = _without_scheme(head) == _without_scheme(self.project.target) + "/-"
            else:
                ok = urllib.parse.urlsplit(head).path.strip("/") == self.project.target
            if ok:
                return match.group(1)
        raise self.error(f"{label} is not {what} of {self.project.display_name}")

    # ------------------------------------------------------------------ transport

    def _call(
        self,
        method: str,
        url: str,
        *,
        payload: dict[str, Any] | None = None,
        params: dict[str, str] | None = None,
        absent_ok: bool = False,
        expect: type[dict] | type[list] = dict,
    ) -> Any:
        """Call the forge and return its JSON answer, a JSON object unless *expect* says list.

        With *absent_ok*, a 404 answers ``None`` instead of raising.
        """
        name = self.project.display_name
        try:
            response = self._client.request(
                method,
                url,
                json=payload,
                params=params,
                headers=self._headers(),
                timeout=self._timeout,
            )
        except httpx.TimeoutException:
            raise self.error(f"{name} did not answer within {self._timeout:g}s") from None
        except httpx.HTTPError as exc:
            raise self.error(f"cannot reach {name} ({type(exc).__name__})") from None
        status = response.status_code
        if status == 404 and absent_ok:
            return None
        if status >= 400:
            raise self.error(_status_reason(status, name, self.missing), status=status)
        try:
            answer = response.json()
        except ValueError:
            answer = None
        if not isinstance(answer, expect):
            shape = "object" if expect is dict else "list"
            raise self.error(f"the {self.noun}'s answer was not a JSON {shape}", status=status)
        return answer


@dataclass(frozen=True)
class FileAtTip:
    """A file as :meth:`ForgeClient.read_file` read it.

    Attributes:
        path: The file's path inside the repository.
        text: The file's content.
        default_branch: The branch it was read from.
        commit: The commit the default branch's tip was at; a branch made for
            a change starts here.
        blob: The file's blob id at that commit.
        last_commit: On GitLab, the last commit that changed the file, which
            a commit replacing it names; ``None`` on GitHub.
    """

    path: str
    text: str
    default_branch: str
    commit: str
    blob: str
    last_commit: str | None = None


class ForgeClient(ForgeConnection):
    """Read a file, and propose a change to it on a branch, in one repository.

    Constructed as :class:`ForgeConnection`. Raises :class:`ForgeError`.
    """

    noun = "repository"
    missing = "the branch, file or request"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._default_branch: str | None = None

    # ------------------------------------------------------------------ operations

    def default_branch(self) -> str:
        """The repository's default branch, asked once per client."""
        if self._default_branch is None:
            root = self._gitlab_project() if self.gitlab else self._github_repo()
            branch = self._call("GET", root).get("default_branch")
            if not isinstance(branch, str) or not branch:
                raise ForgeError("the repository's answer named no default branch")
            self._default_branch = branch
        return self._default_branch

    def read_file(self, path: str) -> FileAtTip:
        """The text of *path* at the tip of the default branch.

        Raises:
            ForgeError: The file is missing, is not UTF-8 text, or the forge
                refused or did not answer.
        """
        branch = self.default_branch()
        commit = self._tip(branch)
        if commit is None:
            raise ForgeError(f"the default branch {branch} was not found")
        found = self._file(path, commit)
        if found is None:
            raise ForgeError(f"{path} is not on {branch}")
        text, blob, last_commit = found
        return FileAtTip(
            path=path,
            text=text,
            default_branch=branch,
            commit=commit,
            blob=blob,
            last_commit=last_commit,
        )

    def commit_file(self, branch: str, base: FileAtTip, text: str, message: str) -> bool:
        """Create *branch* from *base*'s commit with one commit setting *base*'s file to *text*.

        A *branch* that already holds *text* in the file is left as it is.
        One whose file is still *base*'s gets the commit (a branch made by an
        earlier attempt whose commit did not land). Whether the branch exists
        is read before anything is written, never inferred from a refusal; a
        create the forge refuses because the branch appeared meanwhile is
        answered by reading it again.

        Returns:
            Whether a commit was made.

        Raises:
            ForgeError: *branch* is the default branch or not a branch name,
                it exists with other changes to the file, or the forge
                refused or did not answer.
        """
        self._refuse_default(branch, base)
        if self._tip(branch) is not None:
            return self._commit_onto(branch, base, text, message)
        try:
            if not self.gitlab:
                self._call(
                    "POST",
                    f"{self._github_repo()}/git/refs",
                    payload={"ref": f"refs/heads/{branch}", "sha": base.commit},
                )
            else:
                self._write(branch, base, text, message, base.blob, base.last_commit, base.commit)
                return True
        except ForgeError:
            # Which status a forge gives for a branch that already exists is
            # not documented; the branch itself is read instead.
            if not self._appeared(branch):
                raise
            return self._commit_onto(branch, base, text, message)
        self._write(branch, base, text, message, base.blob, base.last_commit, None)
        return True

    def _appeared(self, branch: str) -> bool:
        """Whether *branch* exists after a refused create; a failed read counts as no."""
        try:
            return self._tip(branch) is not None
        except ForgeError:
            return False

    def _commit_onto(self, branch: str, base: FileAtTip, text: str, message: str) -> bool:
        """Finish an existing *branch*: nothing when it holds *text*, a commit when it is *base*'s."""
        found = self._file(base.path, branch)
        if found is not None and found[0] == text:
            return False
        if found is None or found[1] != base.blob:
            raise ForgeError(f"branch {branch} exists with other changes to {base.path}")
        self._write(branch, base, text, message, found[1], found[2], None)
        return True

    def _write(
        self,
        branch: str,
        base: FileAtTip,
        text: str,
        message: str,
        current: str,
        last_commit: str | None,
        start: str | None,
    ) -> None:
        """One commit on *branch* setting *base*'s file to *text*; *start* creates the branch."""
        if self.gitlab:
            action: dict[str, Any] = {
                "action": "update",
                "file_path": base.path,
                "content": text,
            }
            if last_commit:
                action["last_commit_id"] = last_commit
            payload: dict[str, Any] = {
                "branch": branch,
                "commit_message": message,
                "actions": [action],
            }
            if start is not None:
                payload["start_sha"] = start
            self._call("POST", f"{self._gitlab_project()}/repository/commits", payload=payload)
        else:
            self._call(
                "PUT",
                f"{self._github_repo()}/contents/{_quote_path(base.path)}",
                payload={
                    "message": message,
                    "content": base64.b64encode(text.encode("utf-8")).decode("ascii"),
                    "sha": current,
                    "branch": branch,
                },
            )

    def open_change(self, branch: str, title: str, body: str) -> str:
        """Open a pull or merge request from *branch* to the default branch and return its URL.

        One already open from *branch* is returned instead of a second.

        Raises:
            ForgeError: *branch* is the default branch, or the forge refused,
                did not answer, or answered without the request's URL.
        """
        default = self.default_branch()
        self._refuse_default(branch)
        if self.gitlab:
            root = f"{self._gitlab_project()}/merge_requests"
            listed = self._call(
                "GET", root, params={"source_branch": branch, "state": "opened"}, expect=list
            )
            url = _first_url(listed, "web_url")
            if url is None:
                answer = self._call(
                    "POST",
                    root,
                    payload={
                        "source_branch": branch,
                        "target_branch": default,
                        "title": title,
                        "description": body,
                    },
                )
                url = answer.get("web_url")
        else:
            root = f"{self._github_repo()}/pulls"
            owner = self.project.target.split("/", 1)[0]
            listed = self._call(
                "GET", root, params={"head": f"{owner}:{branch}", "state": "open"}, expect=list
            )
            url = _first_url(listed, "html_url")
            if url is None:
                answer = self._call(
                    "POST",
                    root,
                    payload={"title": title, "body": body, "head": branch, "base": default},
                )
                url = answer.get("html_url")
        if not isinstance(url, str) or not url:
            raise ForgeError("the repository's answer carried no request URL")
        return url

    def close_change(self, url: str, note: str) -> str:
        """Close the pull or merge request at *url* with *note*; the branch stays.

        Returns:
            :data:`CLOSED` when this call closed it, :data:`WAS_CLOSED` or
            :data:`WAS_MERGED` when it was no longer open (nothing is posted).

        Raises:
            ForgeError: *url* is not a request of this repository, or the
                forge refused or did not answer.
        """
        if self.gitlab:
            number = self._number(url, _GITLAB_MERGE_RE, "a merge request")
            item = f"{self._gitlab_project()}/merge_requests/{number}"
            state = self._call("GET", item).get("state")
            if state == "merged":
                return WAS_MERGED
            if state != "opened":
                return WAS_CLOSED
            self._call("POST", f"{item}/notes", payload={"body": note})
            self._call("PUT", item, payload={"state_event": "close"})
            return CLOSED
        number = self._number(url, _GITHUB_PULL_RE, "a pull request")
        item = f"{self._github_repo()}/pulls/{number}"
        answer = self._call("GET", item)
        if answer.get("merged") or answer.get("merged_at"):
            return WAS_MERGED
        if answer.get("state") != "open":
            return WAS_CLOSED
        self._call(
            "POST", f"{self._github_repo()}/issues/{number}/comments", payload={"body": note}
        )
        self._call("PATCH", item, payload={"state": "closed"})
        return CLOSED

    # ------------------------------------------------------------------ helpers

    def _refuse_default(self, branch: str, base: FileAtTip | None = None) -> None:
        if (
            not isinstance(branch, str)
            or not branch.strip()
            or branch != branch.strip()
            or branch.startswith(("refs/", "-", "/"))
            or ".." in branch
        ):
            raise ForgeError(f"{branch!r} is not a branch name a change can go on")
        defaults = {self.default_branch()}
        if base is not None:
            defaults.add(base.default_branch)
        if branch in defaults:
            raise ForgeError(f"refusing to commit to the default branch {branch}")

    def _tip(self, branch: str) -> str | None:
        """The commit *branch* points at, or ``None`` when there is no such branch."""
        if self.gitlab:
            quoted = urllib.parse.quote(branch, safe="")
            url = f"{self._gitlab_project()}/repository/branches/{quoted}"
            holder, key = "commit", "id"
        else:
            url = f"{self._github_repo()}/git/ref/heads/{urllib.parse.quote(branch, safe='/')}"
            holder, key = "object", "sha"
        answer = self._call("GET", url, absent_ok=True)
        if answer is None:
            return None
        commit = answer.get(holder)
        sha = commit.get(key) if isinstance(commit, dict) else None
        if not isinstance(sha, str) or not sha:
            raise ForgeError(f"the repository's answer named no commit for {branch}")
        return sha

    def _file(self, path: str, ref: str) -> tuple[str, str, str | None] | None:
        """``(text, blob id, last commit)`` of *path* at *ref*, or ``None`` when absent."""
        if self.gitlab:
            url = f"{self._gitlab_project()}/repository/files/{urllib.parse.quote(path, safe='')}"
            answer = self._call("GET", url, params={"ref": ref}, absent_ok=True)
            blob_key, last_commit_key = "blob_id", "last_commit_id"
        else:
            url = f"{self._github_repo()}/contents/{_quote_path(path)}"
            answer = self._call("GET", url, params={"ref": ref}, absent_ok=True)
            blob_key, last_commit_key = "sha", None
        if answer is None:
            return None
        if not self.gitlab and answer.get("type", "file") != "file":
            raise ForgeError(f"{path} is not a file")
        blob = answer.get(blob_key)
        content = answer.get("content")
        if answer.get("encoding") != "base64" or not isinstance(content, str):
            raise ForgeError(f"the repository did not hand over {path} whole")
        if not isinstance(blob, str) or not blob:
            raise ForgeError(f"the repository's answer named no blob for {path}")
        try:
            text = base64.b64decode(content).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            raise ForgeError(f"{path} is not UTF-8 text") from None
        last_commit = answer.get(last_commit_key) if last_commit_key else None
        return text, blob, last_commit if isinstance(last_commit, str) else None


def _first_url(listed: list[Any], key: str) -> str | None:
    for item in listed:
        value = item.get(key) if isinstance(item, dict) else None
        if isinstance(value, str) and value:
            return value
    return None


def _quote_path(path: str) -> str:
    return urllib.parse.quote(path, safe="/")


def _status_reason(status: int, name: str, missing: str) -> str:
    if status in (401, 403):
        return f"{name} refused the token (HTTP {status})"
    if status == 404:
        return f"{name} or {missing} was not found, or the token cannot see it (HTTP 404)"
    return f"{name} answered HTTP {status}"


def _without_scheme(url: str) -> str:
    return url.split("://", 1)[-1]


__all__ = [
    "CLOSED",
    "DEFAULT_TIMEOUT_S",
    "GITHUB_API",
    "WAS_CLOSED",
    "WAS_MERGED",
    "FileAtTip",
    "ForgeClient",
    "ForgeConnection",
    "ForgeError",
]
