"""The SDK's forge clients: the requests each makes, and what it does with a refusal.

The environment is read under a prefix the caller names; ``SHARE`` stands for any.
"""

from __future__ import annotations

import base64
import io
import json
import urllib.error
from typing import Any

import pytest

from osprey.apps.sdk import forge

TOKEN = "tok-" + "t" * 20
GITLAB = "https://git.example/api/v4/projects/group%2Flibrary"
GITHUB = "https://api.github.com/repos/group/library"
FILES = {"lib/a b/x.screen.json": b"{}", "lib/a b/logo.png": b"\x89PNG\xff"}


class Wire:
    """``urlopen`` with scripted answers; records every request."""

    def __init__(self, *answers: Any) -> None:
        self.answers = list(answers)
        self.requests: list[Any] = []

    def __call__(self, request: Any, timeout: float) -> Any:  # noqa: ARG002
        self.requests.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return io.BytesIO(answer if isinstance(answer, bytes) else json.dumps(answer).encode())

    def made(self) -> list[tuple[str, str]]:
        return [(r.get_method(), r.full_url) for r in self.requests]

    def body(self, index: int) -> Any:
        return json.loads(self.requests[index].data)


def refusal(code: int, body: Any) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        "https://git.example",
        code,
        "x",
        {},  # type: ignore[arg-type]
        io.BytesIO(json.dumps(body).encode()),
    )


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> Wire:
    wire = Wire()
    monkeypatch.setattr(forge.urllib.request, "urlopen", wire)
    return wire


def env(kind: str, **more: str) -> dict[str, str]:
    return {
        "SHARE_FORGE": kind,
        "SHARE_TOKEN": TOKEN,
        "SHARE_PROJECT": "group/library",
    } | more


NOT_SET_UP = "proposing a change is not set up on this deployment"


def make(
    values: dict[str, str], profile_env_key: str | None = "apps.x.services.x.env"
) -> forge.Forge:
    return forge.from_env(
        values, prefix="SHARE", profile_env_key=profile_env_key, not_set_up=NOT_SET_UP
    )


def gitlab() -> forge.Forge:
    return make(env("gitlab", SHARE_FORGE_URL="https://git.example/"))


def github() -> forge.Forge:
    return make(env("GitHub"))


# ── GitLab ───────────────────────────────────────────────────────────────────


def test_gitlab_commits_every_file_in_one_request_on_a_new_branch(wire: Wire) -> None:
    wire.answers = [b"", refusal(404, {"message": "404 File Not Found"}), {"id": "abc"}]
    gitlab().commit(branch="panels/ada/x", base="main", message="add x", files=FILES)

    assert wire.made() == [
        ("HEAD", f"{GITLAB}/repository/files/lib%2Fa%20b%2Fx.screen.json?ref=main"),
        ("HEAD", f"{GITLAB}/repository/files/lib%2Fa%20b%2Flogo.png?ref=main"),
        ("POST", f"{GITLAB}/repository/commits"),
    ]
    assert all(r.get_header("Private-token") == TOKEN for r in wire.requests)
    assert wire.body(2) == {
        "branch": "panels/ada/x",
        "start_branch": "main",
        "commit_message": "add x",
        "actions": [
            {
                "action": "update",
                "file_path": "lib/a b/x.screen.json",
                "content": "{}",
                "encoding": "text",
            },
            {
                "action": "create",
                "file_path": "lib/a b/logo.png",
                "content": base64.b64encode(b"\x89PNG\xff").decode(),
                "encoding": "base64",
            },
        ],
    }


def test_gitlab_opens_a_merge_request_and_removes_a_branch(wire: Wire) -> None:
    wire.answers = [{"web_url": "https://git.example/mr/1"}, b""]
    target = gitlab()
    url = target.open_request(branch="panels/ada/x", base="main", title="t", description="d")
    target.delete_branch("panels/ada/x")

    assert url == "https://git.example/mr/1"
    assert (target.name, target.request_noun) == ("GitLab", "merge request")
    assert wire.made() == [
        ("POST", f"{GITLAB}/merge_requests"),
        ("DELETE", f"{GITLAB}/repository/branches/panels%2Fada%2Fx"),
    ]
    assert wire.body(0)["source_branch"] == "panels/ada/x"
    assert wire.body(0)["target_branch"] == "main"


def test_gitlab_reads_a_file_and_answers_none_for_a_missing_one(wire: Wire) -> None:
    wire.answers = [b"[]", refusal(404, {"message": "404 File Not Found"})]
    target = gitlab()
    assert target.read("lib/navigation.json", "main") == b"[]"
    assert target.read("lib/navigation.json", "main") is None
    assert wire.made()[0] == (
        "GET",
        f"{GITLAB}/repository/files/lib%2Fnavigation.json/raw?ref=main",
    )


def test_gitlab_lists_the_open_merge_requests(wire: Wire) -> None:
    first = {
        "title": "a",
        "source_branch": "panels/ada/x",
        "iid": 41,
        "description": "words",
        "author": {"username": "screen-proposals"},
    }
    wire.answers = [[first, "junk", {"title": "b", "iid": "7", "description": None}]]
    rows = gitlab().open_requests()
    assert [(row.title, row.branch) for row in rows] == [("a", "panels/ada/x"), ("b", "")]
    assert [(row.number, row.description) for row in rows] == [(41, "words"), (None, "")]
    assert [row.opened_by for row in rows] == ["screen-proposals", None]
    assert not any(row.from_fork for row in rows)
    assert gitlab().request_mark == "!"
    assert wire.requests[0].full_url.startswith(f"{GITLAB}/merge_requests?state=opened")


def test_gitlab_names_the_account_the_token_acts_as(wire: Wire) -> None:
    wire.answers = [{"username": "screen-proposals"}, {"message": "ok"}]
    assert gitlab().account() == "screen-proposals"
    assert wire.made() == [("GET", "https://git.example/api/v4/user")]
    assert wire.requests[0].get_header("Private-token") == TOKEN
    with pytest.raises(forge.ForgeError, match="named no account"):
        gitlab().account()


# ── GitHub ───────────────────────────────────────────────────────────────────


def test_github_builds_the_commit_from_blobs_and_never_touches_the_base(wire: Wire) -> None:
    wire.answers = [
        {"object": {"sha": "head1"}},
        {"tree": {"sha": "tree0"}},
        {"sha": "blob1"},
        {"sha": "blob2"},
        {"sha": "tree1"},
        {"sha": "commit1"},
        {"ref": "refs/heads/panels/ada/x"},
    ]
    github().commit(branch="panels/ada/x", base="main", message="add x", files=FILES)

    assert wire.made() == [
        ("GET", f"{GITHUB}/git/ref/heads/main"),
        ("GET", f"{GITHUB}/git/commits/head1"),
        ("POST", f"{GITHUB}/git/blobs"),
        ("POST", f"{GITHUB}/git/blobs"),
        ("POST", f"{GITHUB}/git/trees"),
        ("POST", f"{GITHUB}/git/commits"),
        ("POST", f"{GITHUB}/git/refs"),
    ]
    assert all(r.get_header("Authorization") == f"Bearer {TOKEN}" for r in wire.requests)
    assert base64.b64decode(wire.body(3)["content"]) == b"\x89PNG\xff"
    assert wire.body(4) == {
        "base_tree": "tree0",
        "tree": [
            {"path": "lib/a b/x.screen.json", "mode": "100644", "type": "blob", "sha": "blob1"},
            {"path": "lib/a b/logo.png", "mode": "100644", "type": "blob", "sha": "blob2"},
        ],
    }
    assert wire.body(5) == {"message": "add x", "tree": "tree1", "parents": ["head1"]}
    assert wire.body(6) == {"ref": "refs/heads/panels/ada/x", "sha": "commit1"}


def test_github_opens_a_pull_request_and_removes_a_branch(wire: Wire) -> None:
    wire.answers = [{"html_url": "https://github.com/group/library/pull/4"}, b""]
    target = github()
    url = target.open_request(branch="panels/ada/x", base="main", title="t", description="d")
    target.delete_branch("panels/ada/x")

    assert url == "https://github.com/group/library/pull/4"
    assert (target.name, target.request_noun) == ("GitHub", "pull request")
    assert wire.made() == [
        ("POST", f"{GITHUB}/pulls"),
        ("DELETE", f"{GITHUB}/git/refs/heads/panels/ada/x"),
    ]
    assert wire.body(0) == {"title": "t", "head": "panels/ada/x", "base": "main", "body": "d"}


def test_github_asks_for_a_file_and_reads_it_raw(wire: Wire) -> None:
    wire.answers = [b"", refusal(404, {"message": "Not Found"}), b"[]"]
    target = github()
    assert target.exists("lib/a b/x.screen.json", "main") is True
    assert target.exists("lib/a b/x.screen.json", "main") is False
    assert target.read("lib/navigation.json", "main") == b"[]"
    assert wire.made()[0] == ("HEAD", f"{GITHUB}/contents/lib/a%20b/x.screen.json?ref=main")
    assert wire.requests[2].get_header("Accept") == "application/vnd.github.raw+json"


def test_github_lists_the_open_pull_requests(wire: Wire) -> None:
    wire.answers = [
        [
            {
                "title": "a",
                "html_url": "https://github.com/p/1",
                "head": {"ref": "panels/ada/x", "repo": {"full_name": "Group/Library"}},
                "number": 41,
                "body": "words",
                "user": {"login": "screen-proposals"},
            },
            {"title": "b", "head": None, "body": None},
            {"title": "c", "head": {"ref": "panels/ada/x", "repo": {"full_name": "eve/library"}}},
            {"title": "d", "head": {"ref": "panels/ada/x", "repo": None}},
        ]
    ]
    row, bare, fork, gone = github().open_requests()
    assert (row.opened_by, row.from_fork) == ("screen-proposals", False)
    assert (bare.opened_by, bare.from_fork, fork.from_fork, gone.from_fork) == (
        None,
        True,
        True,
        True,
    )
    assert (row.title, row.web_url, row.branch) == ("a", "https://github.com/p/1", "panels/ada/x")
    assert (row.number, row.description) == (41, "words")
    assert (bare.number, bare.description, bare.branch) == (None, "", "")
    assert github().request_mark == "#"


def test_github_names_the_account_the_token_acts_as(wire: Wire) -> None:
    wire.answers = [{"login": "screen-proposals"}, {}]
    assert github().account() == "screen-proposals"
    assert wire.made() == [("GET", "https://api.github.com/user")]
    with pytest.raises(forge.ForgeError, match="named no account"):
        github().account()


def test_a_github_enterprise_server_is_named_by_its_address(wire: Wire) -> None:
    wire.answers = [[]]
    make(env("github", SHARE_FORGE_URL="https://ghe.example/api/v3")).open_requests()
    assert wire.requests[0].full_url.startswith("https://ghe.example/api/v3/repos/group/library/")


# ── refusals ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("body", "said"),
    [
        ({"message": "You are not allowed to push"}, "You are not allowed to push"),
        ({"error": "insufficient_scope"}, "insufficient_scope"),
        ({"message": {"base": ["Another open merge request exists"]}}, "Another open merge"),
        ({"message": "x" * 5000}, "x" * forge.MAX_ERROR_CHARS),
    ],
)
@pytest.mark.parametrize("target", [gitlab, github])
def test_a_refusal_carries_the_forges_words_capped_and_never_the_token(
    wire: Wire, target: Any, body: Any, said: str
) -> None:
    wire.answers = [refusal(403, body)]
    with pytest.raises(forge.ForgeError) as raised:
        target().open_request(branch="b", base="main", title="t", description="d")
    assert raised.value.response_code == 403
    assert said in raised.value.error_message
    assert len(raised.value.error_message) <= forge.MAX_ERROR_CHARS
    assert TOKEN not in str(raised.value) and TOKEN not in repr(raised.value)


def test_no_answer_is_an_error_with_no_code(wire: Wire) -> None:
    wire.answers = [urllib.error.URLError(f"proxy said {TOKEN}"), TimeoutError()]
    for _ in range(2):
        with pytest.raises(forge.ForgeError) as raised:
            gitlab().delete_branch("b")
        assert raised.value.response_code is None
        assert TOKEN not in raised.value.error_message


def test_a_refusal_other_than_not_found_is_not_a_missing_file(wire: Wire) -> None:
    wire.answers = [refusal(403, {"message": "forbidden"})]
    with pytest.raises(forge.ForgeError):
        gitlab().exists("x", "main")


@pytest.mark.parametrize("target", [gitlab, github])
def test_a_request_with_no_address_is_an_error(wire: Wire, target: Any) -> None:
    wire.answers = [{"iid": 3}]
    with pytest.raises(forge.ForgeError):
        target().open_request(branch="b", base="main", title="t", description="d")


def test_a_file_larger_than_the_cap_is_not_read(wire: Wire) -> None:
    wire.answers = [b"x" * (forge.MAX_READ_BYTES + 5)]
    with pytest.raises(forge.ForgeError, match="larger than"):
        gitlab().read("lib/navigation.json", "main")


# ── the environment ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("missing", ["SHARE_FORGE", "SHARE_TOKEN", "SHARE_PROJECT"])
def test_without_a_forge_a_token_or_a_project_there_is_no_forge(missing: str) -> None:
    values = env("github") | {missing: " "}
    with pytest.raises(
        forge.ForgeNotConfigured, match=f"^{NOT_SET_UP}: {missing} is not set"
    ) as raised:
        make(values)
    assert "apps.x.services.x.env" in str(raised.value)
    assert TOKEN not in str(raised.value)


@pytest.mark.parametrize(
    ("values", "said"),
    [
        (env("gitlab"), "SHARE_FORGE_URL"),
        (env("bitbucket"), "gitlab or github"),
        (env("github", SHARE_PROJECT="library"), "owner/name"),
        (env("github", SHARE_PROJECT="a/b/c"), "owner/name"),
    ],
)
def test_a_forge_that_is_named_wrongly_is_refused_in_words(
    values: dict[str, str], said: str
) -> None:
    with pytest.raises(forge.ForgeNotConfigured, match=said):
        make(values)


def test_without_a_profile_key_the_sentence_names_only_the_env_file() -> None:
    values = env("github") | {"SHARE_TOKEN": ""}
    with pytest.raises(forge.ForgeNotConfigured) as raised:
        make(values, profile_env_key=None)
    said = str(raised.value)
    assert said.startswith(f"{NOT_SET_UP}: SHARE_TOKEN is not set")
    assert "profile.yml" not in said
    assert said.endswith("SHARE_FORGE_URL for a GitLab")


def test_two_unset_variables_are_named_together() -> None:
    with pytest.raises(forge.ForgeNotConfigured, match="SHARE_FORGE, SHARE_TOKEN are not set"):
        make({"SHARE_PROJECT": "group/library"})


def test_the_prefix_decides_which_variables_are_read(wire: Wire) -> None:
    wire.answers = [[]]
    with pytest.raises(forge.ForgeNotConfigured):
        forge.from_env(env("github"), prefix="OTHER", profile_env_key=None, not_set_up="x")
    make(env("github")).open_requests()
    assert wire.requests[0].full_url.startswith(GITHUB)


# ── the folder read ──────────────────────────────────────────────────────────


def test_gitlab_reads_every_file_under_a_folder(wire: Wire) -> None:
    wire.answers = [
        [
            {"type": "tree", "path": "users"},
            {"type": "blob", "path": "users/ada.yml"},
            {"type": "blob", "path": "users/sub dir/bob.yml"},
            "junk",
        ],
        b"login: ada\n",
        b"login: bob\n",
    ]
    files = gitlab().files("/users/", "main")

    assert files == {"users/ada.yml": b"login: ada\n", "users/sub dir/bob.yml": b"login: bob\n"}
    assert wire.made() == [
        (
            "GET",
            f"{GITLAB}/repository/tree?ref=main&recursive=true&per_page=100&page=1&path=users",
        ),
        ("GET", f"{GITLAB}/repository/files/users%2Fada.yml/raw?ref=main"),
        ("GET", f"{GITLAB}/repository/files/users%2Fsub%20dir%2Fbob.yml/raw?ref=main"),
    ]


def test_gitlab_follows_the_tree_pages(wire: Wire) -> None:
    page = [{"type": "blob", "path": f"tiers/t{n:03}.yml"} for n in range(100)]
    wire.answers = [page, [{"type": "blob", "path": "tiers/z.yml"}]] + [b"x"] * 101
    files = gitlab().files("tiers", "main")
    assert len(files) == 101
    assert "page=2" in wire.requests[1].full_url


def test_gitlab_whole_repository_and_a_missing_folder(wire: Wire) -> None:
    wire.answers = [[{"type": "blob", "path": "profile.yml"}], b"a: 1\n"]
    assert gitlab().files("", "main") == {"profile.yml": b"a: 1\n"}
    assert "path=" not in wire.requests[0].full_url
    wire.answers = [refusal(404, {"message": "404 Tree Not Found"})]
    assert gitlab().files("nothing", "main") == {}


def test_github_reads_every_file_under_a_folder_from_one_tree(wire: Wire) -> None:
    wire.answers = [
        {
            "truncated": False,
            "tree": [
                {"type": "blob", "path": "profile.yml"},
                {"type": "tree", "path": "users"},
                {"type": "blob", "path": "users/ada.yml"},
                {"type": "blob", "path": "users-old/eve.yml"},
                {"type": "commit", "path": "users/sub"},
            ],
        },
        b"login: ada\n",
    ]
    assert github().files("users", "main") == {"users/ada.yml": b"login: ada\n"}
    assert wire.made() == [
        ("GET", f"{GITHUB}/git/trees/main?recursive=1"),
        ("GET", f"{GITHUB}/contents/users/ada.yml?ref=main"),
    ]


def test_github_refuses_a_partial_tree_and_a_missing_ref_is_no_files(wire: Wire) -> None:
    wire.answers = [{"truncated": True, "tree": []}, refusal(404, {"message": "Not Found"})]
    with pytest.raises(forge.ForgeError, match="part of the tree"):
        github().files("users", "main")
    assert github().files("users", "gone") == {}


@pytest.mark.parametrize("target", [gitlab, github])
def test_a_folder_of_more_files_than_the_cap_is_refused_before_reading(
    wire: Wire, target: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(forge, "MAX_TREE_FILES", 2)
    rows = [{"type": "blob", "path": f"d/{n}.yml"} for n in range(3)]
    wire.answers = [rows if target is gitlab else {"tree": rows}]
    with pytest.raises(forge.ForgeError, match="more than 2 files"):
        target().files("d", "main")
    assert len(wire.requests) == 1


# ── one branch and its request ───────────────────────────────────────────────


def test_gitlab_finds_a_branch_and_its_open_request(wire: Wire) -> None:
    wire.answers = [
        b"{}",
        refusal(404, {"message": "404 Branch Not Found"}),
        [
            {"source_branch": "settings/r1-other", "web_url": "https://git.example/mr/2"},
            {"source_branch": "settings/r1", "web_url": "https://git.example/mr/3", "iid": 3},
        ],
        [],
    ]
    target = gitlab()
    assert target.branch_exists("settings/r1") is True
    assert target.branch_exists("settings/r1") is False
    found = target.request_for("settings/r1")
    assert found is not None and (found.web_url, found.number) == ("https://git.example/mr/3", 3)
    assert target.request_for("settings/r1") is None
    assert wire.made()[:3] == [
        ("GET", f"{GITLAB}/repository/branches/settings%2Fr1"),
        ("GET", f"{GITLAB}/repository/branches/settings%2Fr1"),
        ("GET", f"{GITLAB}/merge_requests?state=opened&source_branch=settings%2Fr1"),
    ]


def test_github_finds_a_branch_and_its_open_request_never_a_forks(wire: Wire) -> None:
    own = {"ref": "settings/r1", "repo": {"full_name": "group/library"}}
    fork = {"ref": "settings/r1", "repo": {"full_name": "eve/library"}}
    wire.answers = [
        {"ref": "refs/heads/settings/r1"},
        refusal(404, {"message": "Not Found"}),
        [
            {"html_url": "https://github.com/p/9", "head": fork, "number": 8},
            {"html_url": "https://github.com/p/9", "head": own, "number": 9},
        ],
        [{"html_url": "https://github.com/p/8", "head": fork}],
    ]
    target = github()
    assert target.branch_exists("settings/r1") is True
    assert target.branch_exists("settings/r1") is False
    found = target.request_for("settings/r1")
    assert found is not None and found.number == 9
    assert target.request_for("settings/r1") is None
    assert wire.made()[:3] == [
        ("GET", f"{GITHUB}/git/ref/heads/settings/r1"),
        ("GET", f"{GITHUB}/git/ref/heads/settings/r1"),
        ("GET", f"{GITHUB}/pulls?state=open&head=group%3Asettings%2Fr1"),
    ]


@pytest.mark.parametrize("target", [gitlab, github])
def test_a_refusal_other_than_not_found_is_not_a_missing_branch(wire: Wire, target: Any) -> None:
    wire.answers = [refusal(401, {"message": "401 Unauthorized"})]
    with pytest.raises(forge.ForgeError):
        target().branch_exists("settings/r1")


# ── untrusted text ───────────────────────────────────────────────────────────


def test_clean_line_drops_control_characters_and_joins_lines() -> None:
    assert forge.clean_line("a\x00b\r\nc\td\x1b[0m ‮e​", 99) == "ab c d[0m e"
    assert forge.clean_line("x" * 500, 120) == "x" * 120


def test_clean_block_keeps_only_newline_and_tab() -> None:
    assert forge.clean_block("a\x00\r\nb\tc\x07\x0b\x1b⁦", 99) == "a\nb\tc"
    assert len(forge.clean_block("y\n" * 5000, 2000)) <= 2000


def test_code_and_fence_cannot_be_closed_by_the_text() -> None:
    assert forge.code("a`b") == "`a'b`"
    assert forge.code("\x00") == "(empty)"
    assert forge.code("z" * 300) == "`" + "z" * 200 + "`"
    assert forge.inert("``") == "''"
    assert forge.fenced("one\n```\n/merge") == "```text\n| one\n| '''\n| /merge\n```"
