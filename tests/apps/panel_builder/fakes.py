"""A fake forge and a screen document, shared by every suite here. No network."""

from __future__ import annotations

import base64
from collections.abc import Mapping
from typing import Any

from osprey.apps.sdk.forge import ForgeError, OpenRequest

PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(256))


class FakeForge:
    """The forge, as far as a proposal uses it.

    It records what it is asked. A commit is kept as one row per file with
    whether the file was on the base branch, so a test reads what a reviewer
    would see in the change.
    """

    name = "Forge"
    request_noun = "merge request"
    request_mark = "!"
    #: The account the token acts as; ``None`` is a forge that names none.
    account_name: str | None = "screen-proposals"

    def __init__(
        self,
        existing: set[str] | None = None,
        *,
        fail_request: bool = False,
        contents: Mapping[str, bytes] | None = None,
    ) -> None:
        self.contents = dict(contents or {})
        self.existing = set(existing or ()) | set(self.contents)
        self.fail_request = fail_request
        self.commits_created: list[dict[str, Any]] = []
        self.requests_created: list[dict[str, Any]] = []
        self.branches_deleted: list[str] = []
        self.open_rows: list[OpenRequest] = []
        self.refuse_reads: ForgeError | None = None
        self.account_calls = 0

    def exists(self, path: str, ref: str) -> bool:  # noqa: ARG002
        return path in self.existing

    def read(self, path: str, ref: str) -> bytes | None:  # noqa: ARG002
        return self.contents.get(path)

    def commit(self, *, branch: str, base: str, message: str, files: Mapping[str, bytes]) -> None:
        actions = []
        for path, data in files.items():
            try:
                content, encoding = data.decode("utf-8"), "text"
            except UnicodeDecodeError:
                content, encoding = base64.b64encode(data).decode("ascii"), "base64"
            actions.append(
                {
                    "action": "update" if path in self.existing else "create",
                    "file_path": path,
                    "content": content,
                    "encoding": encoding,
                }
            )
        self.commits_created.append(
            {"branch": branch, "start_branch": base, "commit_message": message, "actions": actions}
        )

    def open_request(self, *, branch: str, base: str, title: str, description: str) -> str:
        if self.fail_request:
            raise RuntimeError("409 another request exists")
        self.requests_created.append(
            {
                "source_branch": branch,
                "target_branch": base,
                "title": title,
                "description": description,
            }
        )
        return "https://forge.example/mr/7"

    def open_requests(self) -> list[OpenRequest]:
        if self.refuse_reads is not None:
            raise self.refuse_reads
        return self.open_rows

    def files(self, path: str, ref: str) -> dict[str, bytes]:  # noqa: ARG002
        folder = path.strip("/") + "/" if path.strip("/") else ""
        return {name: data for name, data in self.contents.items() if name.startswith(folder)}

    def request_for(self, branch: str) -> OpenRequest | None:
        return next((row for row in self.open_requests() if row.branch == branch), None)

    def branch_exists(self, branch: str) -> bool:
        made = {commit["branch"] for commit in self.commits_created}
        return branch in made and branch not in self.branches_deleted

    def delete_branch(self, branch: str) -> None:
        self.branches_deleted.append(branch)

    def account(self) -> str:
        self.account_calls += 1
        if self.account_name is None:
            raise ForgeError(None, "the forge named no account for the token")
        return self.account_name


def screen(children: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "schemaVersion": "1.1",
        "kind": "screen",
        "id": "ada/rf-overview",
        "root": {"id": "w-1", "type": "absolute-canvas", "props": {}, "children": children or []},
    }
