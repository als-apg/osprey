"""A fake forge holding a deployment repository, for the service's tests. No network.

The shipped service never runs against it: tests and the walk launcher hand it
to ``create_app(forge=...)``.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

from osprey.apps.sdk.forge import OpenRequest


class FakeForge:
    """The forge, as far as the change-proposals service uses it.

    ``contents`` is the base branch, by repository path. It records every read,
    commit, request and deleted branch; an opened request is open from then on,
    so a retry finds it through :meth:`request_for`.
    """

    name = "Forge"
    request_noun = "merge request"
    request_mark = "!"

    def __init__(self, contents: Mapping[str, str | bytes] | None = None) -> None:
        self.contents = {
            path: data.encode("utf-8") if isinstance(data, str) else data
            for path, data in (contents or {}).items()
        }
        self.reads: list[str] = []
        self.commits_created: list[dict[str, Any]] = []
        self.requests_created: list[dict[str, Any]] = []
        self.branches_deleted: list[str] = []
        self.open_rows: list[OpenRequest] = []
        self.open_requests_calls = 0
        #: Seconds each commit takes.
        self.commit_delay = 0.0

    def exists(self, path: str, ref: str) -> bool:  # noqa: ARG002
        self.reads.append(path)
        return path in self.contents

    def read(self, path: str, ref: str) -> bytes | None:  # noqa: ARG002
        self.reads.append(path)
        return self.contents.get(path)

    def files(self, path: str, ref: str) -> dict[str, bytes]:  # noqa: ARG002
        self.reads.append(path + "/")
        folder = path.strip("/") + "/" if path.strip("/") else ""
        return {name: data for name, data in self.contents.items() if name.startswith(folder)}

    def commit(self, *, branch: str, base: str, message: str, files: Mapping[str, bytes]) -> None:
        if self.commit_delay:
            time.sleep(self.commit_delay)
        self.commits_created.append(
            {
                "branch": branch,
                "base": base,
                "message": message,
                "files": {path: data.decode("utf-8") for path, data in files.items()},
                "added": sorted(path for path in files if path not in self.contents),
            }
        )

    def open_request(self, *, branch: str, base: str, title: str, description: str) -> str:
        url = f"https://forge.example/mr/{len(self.requests_created) + 1}"
        self.requests_created.append(
            {"branch": branch, "base": base, "title": title, "description": description}
        )
        self.open_rows.append(OpenRequest(title=title, web_url=url, branch=branch, created_at=None))
        return url

    def open_requests(self) -> list[OpenRequest]:
        self.open_requests_calls += 1
        return list(self.open_rows)

    def request_for(self, branch: str) -> OpenRequest | None:
        return next((row for row in self.open_rows if row.branch == branch), None)

    def branch_exists(self, branch: str) -> bool:
        made = [commit["branch"] for commit in self.commits_created]
        return made.count(branch) > self.branches_deleted.count(branch)

    def delete_branch(self, branch: str) -> None:
        self.branches_deleted.append(branch)

    def account(self) -> str:
        return "change-proposals"
