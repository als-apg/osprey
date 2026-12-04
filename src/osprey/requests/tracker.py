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
variables are honoured, as for every outbound call the deployment makes. The
project, headers, timeout and failure reasons are the forge connection's
(:class:`~osprey.requests.forge.ForgeConnection`), which the limit-change
client shares.
"""

from __future__ import annotations

import re

from osprey.requests.config import MirrorTracker
from osprey.requests.forge import (
    DEFAULT_TIMEOUT_S,
    GITHUB_API,
    ForgeConnection,
    ForgeError,
)

#: The trailing item number of an issue URL, before any fragment or query.
_ITEM_NUMBER_RE = re.compile(r"/issues/(\d+)/?(?:[?#].*)?$")


class TrackerError(ForgeError):
    """A tracker operation failed.

    Attributes:
        reason: A short reason, free of the token and the response body.
        status: The HTTP status the tracker answered, or ``None`` when it gave
            no answer (unreachable, timed out) or the call was never made.
    """


class TrackerClient(ForgeConnection):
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

    error = TrackerError
    noun = "tracker"
    missing = "the item"

    @property
    def tracker(self) -> MirrorTracker:
        """The tracker this client posts to."""
        return self.project

    # ------------------------------------------------------------------ operations

    def open_item(self, title: str, body: str) -> str:
        """Open an item and return its URL.

        Raises:
            TrackerError: The tracker refused, did not answer, or answered
                without the item's URL.
        """
        if self.gitlab:
            answer = self._call(
                "POST",
                f"{self._gitlab_project()}/issues",
                payload={"title": title, "description": body},
            )
            url = answer.get("web_url")
        else:
            answer = self._call(
                "POST", f"{self._github_repo()}/issues", payload={"title": title, "body": body}
            )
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
        number = self._number(item_url, _ITEM_NUMBER_RE, "an issue", label="the item URL")
        if self.gitlab:
            url = f"{self._gitlab_project()}/issues/{number}/notes"
        else:
            url = f"{self._github_repo()}/issues/{number}/comments"
        self._call("POST", url, payload={"body": body})
        return item_url


__all__ = [
    "DEFAULT_TIMEOUT_S",
    "GITHUB_API",
    "TrackerClient",
    "TrackerError",
]
