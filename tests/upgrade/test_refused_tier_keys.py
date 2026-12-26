"""The keys a login file could hold in the retired layer directory and may not hold in ``tiers/``.

The move into ``tiers/`` keeps a file's text, so the build refuses such a file
afterwards. The guided roster entry has to name each key where it stands. What
the build refuses is asked of the build here, before and after the edits the
entry's guide describes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.cli import build_profile_merge
from osprey.cli.build_profile_merge import resolve_profile_document
from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_connectors.errors import BuildProfileError
from osprey_facility.ledger import load_entry_function, load_ledger, verify_examples
from tests.upgrade.entry_steps import apply_step, write_file, write_files

ENTRY = "022-roster-keys-to-tier-by-hand"
OLD_DIR = "personas"  # retired-spelling
ENABLED = "modules.web_terminals.enabled"
LOGIN = "tiers/reader.yml"

remaining = load_entry_function(DEPLOYMENT_ENTRIES / ENTRY / "check.py", "remaining")
move = load_entry_function(
    DEPLOYMENT_ENTRIES / f"006-{OLD_DIR}-dir-to-tiers" / "step.py",
    "plan",
)

PROFILE = """\
name: Example deployment
skills: [session-report, build-interview]
web_panels: [ariel, bluesky]
config:
  modules.web_terminals:
    enabled: true
  claude_code.permissions.deny: [Bash, WebFetch]
"""


def _repo(root: Path, login: str, rel: str = LOGIN) -> Path:
    return write_files(root, {"profile.yml": PROFILE, rel: login})


def _render(root: Path, rel: str = LOGIN) -> dict[str, Any]:
    path = root / rel
    return resolve_profile_document(yaml.safe_load(path.read_text()), path, warn=False).raw


def _attached(line: int, key: str) -> str:
    return (
        f"`{LOGIN}` line {line} states `{key}`, which the build sets for every login: "
        "delete it here and leave `profile.yml` as it is."
    )


def _exclude(line: int) -> str:
    return (
        f"`{LOGIN}` line {line} states `exclude`, but a login cannot take anything away from "
        "the deployment: keep the entries out as the guide shows, then delete it."
    )


# ── Every key, however it is spelled ────────────────────────────────────────


@pytest.mark.parametrize(
    ("login", "expected"),
    [
        ("name: R\nexclude:\n  skills: [build-interview]\n", [_exclude(2)]),
        ("name: R\nexclude:\n", [_exclude(2)]),
        ("deploy_services: false\n", [_attached(1, "deploy_services")]),
        ("name: R\nservices: {}\n", [_attached(2, "services")]),
        (f"config:\n  {ENABLED}: false\n", [_attached(2, ENABLED)]),
        (
            "config:\n  modules:\n    web_terminals:\n      enabled: false\n",
            [_attached(4, ENABLED)],
        ),
        ("config:\n  modules.web_terminals:\n    enabled: false\n", [_attached(3, ENABLED)]),
        ("config:\n  modules:\n    web_terminals.enabled: false\n", [_attached(3, ENABLED)]),
        ("deploy_services: true\n", [_attached(1, "deploy_services")]),
        (
            "x-shared: &attached\n  deploy_services: false\n<<: *attached\n",
            [_attached(2, "deploy_services")],
        ),
        (
            "x-off: &off\n  enabled: false\nconfig:\n  modules.web_terminals:\n    <<: *off\n",
            [_attached(2, ENABLED)],
        ),
        (
            f"services: {{}}\nconfig:\n  {ENABLED}: false\nexclude: {{}}\ndeploy_services: false\n",
            [
                _attached(1, "services"),
                _attached(3, ENABLED),
                _exclude(4),
                _attached(5, "deploy_services"),
            ],
        ),
    ],
)
def test_a_key_the_build_refuses_is_named_where_it_stands(
    tmp_path: Path, login: str, expected: list[str]
) -> None:
    _repo(tmp_path, login)

    with pytest.raises(BuildProfileError, match="spells"):
        _render(tmp_path)
    assert remaining(tmp_path) == expected


def test_no_attachment_key_of_the_build_is_missing(tmp_path: Path) -> None:
    keys = [key for key, _forced in build_profile_merge._ATTACHMENT_FACTS]
    config = {build_profile_merge._WEB_TERMINALS_ENABLED: False}
    _repo(tmp_path, yaml.safe_dump({**dict.fromkeys(keys), "config": config}, sort_keys=False))

    assert remaining(tmp_path) == [
        *(_attached(line, key) for line, key in enumerate(keys, start=1)),
        _attached(len(keys) + 2, ENABLED),
    ]


def test_a_file_moved_from_the_retired_directory_is_named_at_its_new_place(
    tmp_path: Path,
) -> None:
    _repo(tmp_path, "name: R\ndeploy_services: false\n", f"{OLD_DIR}/reader.yml")
    assert remaining(tmp_path) == []

    apply_step(move, tmp_path)

    assert remaining(tmp_path) == [_attached(2, "deploy_services")]


def test_a_login_file_that_is_a_link_is_named(tmp_path: Path) -> None:
    _repo(tmp_path, "services: {}\n", "elsewhere/reader.yml")
    (tmp_path / "tiers").mkdir()
    (tmp_path / LOGIN).symlink_to("../elsewhere/reader.yml")

    assert remaining(tmp_path) == [_attached(1, "services")]


# ── What stays ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "login",
    [
        "name: R\nskills: [writing-bluesky-plans]\n",
        "x-notes: {exclude: [a], services: {}, deploy_services: false}\n",
        "config:\n  web.panels.okf.enabled: false\n",
        "config:\n  claude_code.servers.ariel.enabled: false\n",
        "# exclude: {skills: [a]}\nname: R\n",
        "[exclude, services]\n",
        "",
    ],
)
def test_other_keys_of_a_login_file_are_not_named(tmp_path: Path, login: str) -> None:
    _repo(tmp_path, login)
    assert remaining(tmp_path) == []


@pytest.mark.parametrize(
    "rel",
    ["profile.yml", "profiles/night.yml", "tiers/reader.yaml", "tiers/.reader.yml"],
)
def test_the_keys_stay_where_no_login_is_read(tmp_path: Path, rel: str) -> None:
    write_file(tmp_path, "profile.yml", PROFILE)
    write_file(
        tmp_path,
        rel,
        f"name: x\nservices: {{}}\nexclude: {{skills: [a]}}\nconfig:\n  {ENABLED}: true\n",
    )
    assert remaining(tmp_path) == []


# ── A file that is not valid YAML ───────────────────────────────────────────

BROKEN = (
    f"`{LOGIN}` is not valid YAML and seems to state a key a login file may not: "
    "repair it, then run the upgrade again."
)


@pytest.mark.parametrize(
    ("login", "expected"),
    [
        ("exclude:\n  skills: [a\n", [BROKEN]),
        ("name: [R\nservices: {}\n", [BROKEN]),
        ("{name: R, deploy_services: false\n", [BROKEN]),
        (f"name: [R\nconfig:\n  {ENABLED}: false\n", [BROKEN]),
        ("name: [R\nconfig:\n  modules.web_terminals:\n    enabled: false\n", [BROKEN]),
        ("name: [R\n# exclude: {}\n", []),
    ],
)
def test_a_broken_login_file_is_named_when_it_seems_to_hold_one(
    tmp_path: Path, login: str, expected: list[str]
) -> None:
    _repo(tmp_path, login)
    assert remaining(tmp_path) == expected


# ── The guide's remedies ────────────────────────────────────────────────────


def test_the_build_accepts_the_file_without_the_attachment_lines(tmp_path: Path) -> None:
    _repo(tmp_path, "name: R\nconfig:\n  control_system.writes: never\n")

    render = _render(tmp_path)

    assert (render["deploy_services"], render["services"]) == (False, {})
    assert render["config"][ENABLED] is False


def test_own_lists_keep_an_entry_from_one_login(tmp_path: Path) -> None:
    _repo(tmp_path, "name: R\nlists: own\nskills: [session-report]\nweb_panels: [ariel]\n")
    write_file(tmp_path, "tiers/writer.yml", "name: W\n")

    assert remaining(tmp_path) == []
    render = _render(tmp_path)
    assert (render["skills"], render["web_panels"]) == (["session-report"], ["ariel"])
    assert "build-interview" in _render(tmp_path, "tiers/writer.yml")["skills"]


@pytest.mark.parametrize(
    "edited",
    [
        PROFILE.replace(", build-interview", "").replace(", WebFetch", ""),
        PROFILE + "exclude:\n  skills: [build-interview]\n"
        "  config:\n    claude_code.permissions.deny: [WebFetch]\n",
    ],
    ids=["shorter-list", "exclude-in-the-profile"],
)
def test_an_entry_out_of_the_profile_is_added_back_by_the_logins_that_keep_it(
    tmp_path: Path, edited: str
) -> None:
    _repo(tmp_path, "name: R\n")
    write_file(tmp_path, "profile.yml", edited)
    write_file(
        tmp_path,
        "tiers/writer.yml",
        "name: W\nskills: [build-interview]\nconfig:\n  claude_code.permissions.deny: [WebFetch]\n",
    )

    assert remaining(tmp_path) == []
    reader, writer = _render(tmp_path), _render(tmp_path, "tiers/writer.yml")
    assert reader["skills"] == ["session-report"]
    assert reader["config"]["claude_code.permissions.deny"] == ["Bash"]
    assert writer["skills"] == ["session-report", "build-interview"]
    assert writer["config"]["claude_code.permissions.deny"] == ["Bash", "WebFetch"]


def test_a_guard_hook_reaches_a_login_with_its_own_lists(tmp_path: Path) -> None:
    _repo(tmp_path, "name: R\nlists: own\nhooks: [error-guidance]\n")
    write_file(tmp_path, "profile.yml", PROFILE + "hooks: [approval, turn-state]\n")

    assert sorted(_render(tmp_path)["hooks"]) == ["approval", "error-guidance"]


def test_the_entry_holds_an_example_of_each_key() -> None:
    (entry,) = [
        entry
        for entry in load_ledger(DEPLOYMENT_ENTRIES, "deployment")[0]
        if entry.path.name == ENTRY
    ]
    assert verify_examples(entry) == []
    named = "\n".join(path.read_text() for path in (entry.path / "example").glob("*/remaining.yml"))
    for key in ("exclude", "deploy_services", "services", ENABLED):
        assert f"states `{key}`" in named
