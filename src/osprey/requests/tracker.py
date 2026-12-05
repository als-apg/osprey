"""The client requests reach a tracker with.

Three operations: :meth:`TrackerClient.search` finds items whose text matches,
so a receiver can see what is already filed; :meth:`TrackerClient.open_item`
opens an item with labels; :meth:`TrackerClient.add_note` adds a note to an
item. The forge is picked from the tracker value's form (see
:mod:`osprey.requests.config`): ``owner/name`` is a GitHub repository, an
``http(s)`` project URL is a GitLab project, gitlab.com or self-hosted.

Opening and noting return the item's URL; that URL is what a caller keeps to
add a note later. A search returns at most *limit* items, each a mapping of
``title``, ``url`` and ``state`` (``open`` or ``closed`` on both forges). Every failure raises :class:`TrackerError`, whose message is a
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
from collections.abc import Sequence

from osprey.requests.config import Tracker
from osprey.requests.forge import (
    DEFAULT_TIMEOUT_S,
    GITHUB_API,
    ForgeConnection,
    ForgeError,
)

#: The trailing item number of an issue URL, before any fragment or query.
_ITEM_NUMBER_RE = re.compile(r"/issues/(\d+)/?(?:[?#].*)?$")

#: Items a search returns unless the caller asks for another count.
DEFAULT_SEARCH_LIMIT = 5

#: The most items one search asks for: one page on both forges.
_MAX_SEARCH_LIMIT = 100

#: An item state as GitLab names it, to the name both forges share.
_GITLAB_STATES = {"opened": "open", "closed": "closed"}


class TrackerError(ForgeError):
    """A tracker operation failed.

    Attributes:
        reason: A short reason, free of the token and the response body.
        status: The HTTP status the tracker answered, or ``None`` when it gave
            no answer (unreachable, timed out) or the call was never made.
    """


class TrackerClient(ForgeConnection):
    """Search, open and note items on one GitHub repository or GitLab project.

    Args:
        tracker: The tracker, parsed or as the ``requests.tracker.url`` text.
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
    def tracker(self) -> Tracker:
        """The tracker this client posts to."""
        return self.project

    # ------------------------------------------------------------------ operations

    def search(self, text: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict[str, str]]:
        """The items whose title or body matches *text*, at most *limit* of them.

        Pull and merge requests are not items. Blank *text* or a *limit* below
        one asks nothing and returns no items; a *limit* above one page is cut
        to a page. Entries the tracker answers without a title or URL are left out.

        Returns:
            One ``{"title", "url", "state"}`` mapping per item, in the
            tracker's order; ``state`` is ``open`` or ``closed``.

        Raises:
            TrackerError: The tracker refused, did not answer, or answered
                in a shape that is not a list of items.
        """
        query = " ".join(text.split())
        if not query or limit < 1:
            return []
        count = min(limit, _MAX_SEARCH_LIMIT)
        if self.gitlab:
            entries = self._call(
                "GET",
                f"{self._gitlab_project()}/issues",
                params={"search": query, "per_page": str(count)},
                expect=list,
            )
            url_key = "web_url"
        else:
            answer = self._call(
                "GET",
                f"{self._github_api}/search/issues",
                params={
                    "q": f"{query} repo:{self.project.target} is:issue",
                    "per_page": str(count),
                },
            )
            entries = answer.get("items")
            if not isinstance(entries, list):
                raise TrackerError("the tracker's answer carried no item list")
            url_key = "html_url"
        found: list[dict[str, str]] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            title, url, state = entry.get("title"), entry.get(url_key), entry.get("state")
            if not isinstance(title, str) or not isinstance(url, str) or not url:
                continue
            if self.gitlab:
                state = _GITLAB_STATES.get(state, state) if isinstance(state, str) else ""
            found.append(
                {"title": title, "url": url, "state": state if isinstance(state, str) else ""}
            )
            if len(found) == count:
                break
        return found

    def open_item(self, title: str, body: str, labels: Sequence[str] = ()) -> str:
        """Open an item carrying *labels* and return its URL.

        Blank labels are dropped; with none left, no labels are sent.

        Raises:
            TrackerError: The tracker refused, did not answer, or answered
                without the item's URL.
        """
        names = [label.strip() for label in labels if label.strip()]
        if self.gitlab:
            payload: dict[str, object] = {"title": title, "description": body}
            if names:
                payload["labels"] = ",".join(names)
            answer = self._call("POST", f"{self._gitlab_project()}/issues", payload=payload)
            url = answer.get("web_url")
        else:
            payload = {"title": title, "body": body}
            if names:
                payload["labels"] = names
            answer = self._call("POST", f"{self._github_repo()}/issues", payload=payload)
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
    "DEFAULT_SEARCH_LIMIT",
    "DEFAULT_TIMEOUT_S",
    "GITHUB_API",
    "TrackerClient",
    "TrackerError",
]
