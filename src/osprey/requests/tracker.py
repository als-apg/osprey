"""The client the record service mirrors requests to a tracker with.

Two operations: :meth:`TrackerClient.open_item` opens an item for a request,
:meth:`TrackerClient.add_note` adds the request's outcome to that item. The
forge is picked from the tracker value's form (see
:mod:`osprey.requests.config`): ``owner/name`` is a GitHub repository, an
``http(s)`` project URL is a GitLab project, gitlab.com or self-hosted.

Both operations return the item's URL; that URL is what a caller keeps to add
a note later. Every failure raises :class:`TrackerError`, whose message is a
short reason for an operator to read. It never carries the token or the
tracker's response body: the body of a refusal can echo what was posted, and
what is posted carries logins and machine facts.

The token is an argument, never read from the environment here. Proxy
variables are honoured, as for every outbound call the deployment makes.
"""

from __future__ import annotations

import re
import urllib.parse
from typing import Any

import httpx

from osprey.requests.config import TRACKER_GITLAB, MirrorTracker, _parse_tracker

#: Seconds an operation waits for the tracker before it gives up.
DEFAULT_TIMEOUT_S = 10.0

#: The GitHub REST API root.
GITHUB_API = "https://api.github.com"

_GITHUB_API_VERSION = "2022-11-28"

#: The trailing item number of an issue URL, before any fragment or query.
_ITEM_NUMBER_RE = re.compile(r"/issues/(\d+)/?(?:[?#].*)?$")


class TrackerError(Exception):
    """A tracker operation failed.

    Attributes:
        reason: A short reason, free of the token and the response body.
        status: The HTTP status the tracker answered, or ``None`` when it gave
            no answer (unreachable, timed out) or the call was never made.
    """

    def __init__(self, reason: str, *, status: int | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.status = status


class TrackerClient:
    """Open items and add notes on one GitHub repository or GitLab project.

    Args:
        tracker: The tracker, parsed or as the ``requests.mirror.tracker`` text.
        token: The token to authenticate with.
        timeout: Seconds to wait for the tracker on each call.
        github_api: The GitHub API root; only tests and GitHub Enterprise
            change it.
        client: An ``httpx.Client`` to use instead of one this client opens
            (and therefore does not close).

    Raises:
        TrackerError: The tracker value is not a tracker, or the token is empty.
    """

    def __init__(
        self,
        tracker: MirrorTracker | str,
        token: str,
        *,
        timeout: float = DEFAULT_TIMEOUT_S,
        github_api: str = GITHUB_API,
        client: httpx.Client | None = None,
    ) -> None:
        if isinstance(tracker, str):
            parsed = _parse_tracker(tracker.strip()) if tracker.strip() else None
            if parsed is None:
                raise TrackerError("the tracker value is neither owner/name nor a project URL")
            tracker = parsed
        if not token:
            raise TrackerError("no tracker token is set")
        self.tracker = tracker
        self._token = token
        self._timeout = timeout
        self._github_api = github_api.rstrip("/")
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client(timeout=timeout)

    # ------------------------------------------------------------------ lifecycle

    def close(self) -> None:
        """Release the HTTP client this tracker client opened. Idempotent."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> TrackerClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ------------------------------------------------------------------ operations

    def open_item(self, title: str, body: str) -> str:
        """Open an item and return its URL.

        Raises:
            TrackerError: The tracker refused, did not answer, or answered
                without the item's URL.
        """
        if self.tracker.kind == TRACKER_GITLAB:
            answer = self._post(
                f"{self._gitlab_project()}/issues", {"title": title, "description": body}
            )
            url = answer.get("web_url")
        else:
            answer = self._post(f"{self._github_repo()}/issues", {"title": title, "body": body})
            url = answer.get("html_url")
        if not isinstance(url, str) or not url:
            raise TrackerError("the tracker's answer carried no item URL")
        return url

    def add_note(self, item_url: str, body: str) -> str:
        """Add a note to the item at *item_url* and return the item's URL.

        Raises:
            TrackerError: *item_url* is not an item of this tracker, or the
                tracker refused or did not answer.
        """
        number = self._item_number(item_url)
        if self.tracker.kind == TRACKER_GITLAB:
            self._post(f"{self._gitlab_project()}/issues/{number}/notes", {"body": body})
        else:
            self._post(f"{self._github_repo()}/issues/{number}/comments", {"body": body})
        return item_url

    # ------------------------------------------------------------------ forge shapes

    def _gitlab_project(self) -> str:
        scheme, _, rest = self.tracker.target.partition("://")
        host, _, path = rest.partition("/")
        return f"{scheme}://{host}/api/v4/projects/{urllib.parse.quote(path, safe='')}"

    def _github_repo(self) -> str:
        return f"{self._github_api}/repos/{self.tracker.target}"

    def _headers(self) -> dict[str, str]:
        if self.tracker.kind == TRACKER_GITLAB:
            return {"PRIVATE-TOKEN": self._token}
        return {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": _GITHUB_API_VERSION,
        }

    def _item_number(self, item_url: str) -> str:
        """The issue number of *item_url*, which must be an issue of this tracker."""
        match = _ITEM_NUMBER_RE.search(item_url)
        if match is not None:
            head = item_url[: match.start()]
            if self.tracker.kind == TRACKER_GITLAB:
                ok = _without_scheme(head) == _without_scheme(self.tracker.target) + "/-"
            else:
                ok = urllib.parse.urlsplit(head).path.strip("/") == self.tracker.target
            if ok:
                return match.group(1)
        raise TrackerError(f"the item URL is not an issue of {self.tracker.display_name}")

    # ------------------------------------------------------------------ transport

    def _post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self._client.post(
                url, json=payload, headers=self._headers(), timeout=self._timeout
            )
        except httpx.TimeoutException:
            raise TrackerError(
                f"{self.tracker.display_name} did not answer within {self._timeout:g}s"
            ) from None
        except httpx.HTTPError as exc:
            raise TrackerError(
                f"cannot reach {self.tracker.display_name} ({type(exc).__name__})"
            ) from None
        status = response.status_code
        if status >= 400:
            raise TrackerError(_status_reason(status, self.tracker.display_name), status=status)
        try:
            answer = response.json()
        except ValueError:
            answer = None
        if not isinstance(answer, dict):
            raise TrackerError("the tracker's answer was not a JSON object", status=status)
        return answer


def _status_reason(status: int, name: str) -> str:
    if status in (401, 403):
        return f"{name} refused the token (HTTP {status})"
    if status == 404:
        return f"{name} or the item was not found, or the token cannot see it (HTTP 404)"
    return f"{name} answered HTTP {status}"


def _without_scheme(url: str) -> str:
    return url.split("://", 1)[-1]


__all__ = [
    "DEFAULT_TIMEOUT_S",
    "GITHUB_API",
    "TrackerClient",
    "TrackerError",
]
