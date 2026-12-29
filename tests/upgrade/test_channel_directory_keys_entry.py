"""The entries renaming the channel directory's EPICS-worded keys.

The entries' own examples cover the plain cases. These cover every spelling a
``config:`` block can give a key, what a checked-in example cannot hold (a
link, a nested git repository, line endings), and hold the guided entry to
naming whatever the automatic one leaves.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_facility.ledger import load_entry_function
from tests.upgrade.entry_steps import apply_step, write_file

plan = load_entry_function(DEPLOYMENT_ENTRIES / "020-channel-directory-keys" / "step.py", "plan")
remaining = load_entry_function(
    DEPLOYMENT_ENTRIES / "029-channel-directory-keys-by-hand" / "check.py", "remaining"
)

OLD_PROFILE = "config:\n  pv_directory:\n    type: channelfinder\n"
NEW_PROFILE = OLD_PROFILE.replace("pv_directory", "channel_directory")

RENAMED = [
    ("pv_directory.type", "channelfinder", "channel_directory.type"),
    (
        "pv_directory.display.ioc_health_suffixes.heartbeat",
        "HB",
        "channel_directory.display.server_health_suffixes.heartbeat",
    ),
    (
        "channel_directory.display.ioc_health_suffixes.heartbeat",
        "HB",
        "channel_directory.display.server_health_suffixes.heartbeat",
    ),
    (
        "claude_code.servers.pv-directory.enabled",
        False,
        "claude_code.servers.channel-directory.enabled",
    ),
]


def _nested(path: str, value: Any) -> dict[str, Any]:
    head, _, rest = path.partition(".")
    return {head: _nested(rest, value) if rest else value}


def _mixed(path: str, value: Any) -> dict[str, Any]:
    head, _, rest = path.partition(".")
    return {head: {rest: value}}


def _dotted(path: str, value: Any) -> dict[str, Any]:
    return {path: value}


@pytest.mark.parametrize("flow", [False, True], ids=["block", "flow"])
@pytest.mark.parametrize("spelling", [_dotted, _nested, _mixed])
@pytest.mark.parametrize(("old", "value", "new"), RENAMED)
def test_every_spelling_is_renamed_and_keeps_its_value(
    tmp_path: Path, old: str, value: Any, new: str, spelling: Any, flow: bool
) -> None:
    profile = write_file(
        tmp_path,
        "profile.yml",
        yaml.safe_dump({"config": spelling(old, value)}, default_flow_style=flow),
    )
    assert remaining(tmp_path)

    apply_step(plan, tmp_path)

    assert yaml.safe_load(profile.read_text(encoding="utf-8")) == {"config": spelling(new, value)}
    assert plan(tmp_path) == {}
    assert remaining(tmp_path) == []


def test_only_the_key_changes(tmp_path: Path) -> None:
    text = (
        "# pv_directory: a note at the top\r\n"
        "config:\r\n"
        "    'pv_directory':  # kept\r\n"
        "        type:   channelfinder\r\n"
        "    note: pv_directory\r\n"
    )
    write_file(tmp_path, "profile.yml", text)

    assert plan(tmp_path) == {
        "profile.yml": text.replace("'pv_directory'", "'channel_directory'").encode()
    }


def test_the_old_name_outside_a_config_block_is_no_key(tmp_path: Path) -> None:
    write_file(tmp_path, "profile.yml", "pv_directory: {}\nconfig:\n  other.pv_directory: 1\n")
    assert plan(tmp_path) == {}
    assert remaining(tmp_path) == []


@pytest.mark.parametrize(
    ("config", "left"),
    [
        ({"pv_directory": None, "channel_directory": {"type": "x"}}, "pv_directory"),
        ({"pv_directory.type": "x", "channel_directory.type": "x"}, "pv_directory.type"),
        (
            {"claude_code.servers": {"pv-directory.enabled": True, "channel-directory": {}}},
            "claude_code.servers: pv-directory.enabled",
        ),
        (
            {
                "channel_directory.display": {
                    "ioc_health_suffixes": {},
                    "server_health_suffixes": {},
                }
            },
            "channel_directory.display: ioc_health_suffixes",
        ),
    ],
)
def test_a_key_under_both_names_is_left_and_named(
    tmp_path: Path, config: dict[str, Any], left: str
) -> None:
    write_file(tmp_path, "profile.yml", yaml.safe_dump({"config": config}))
    assert plan(tmp_path) == {}
    (sentence,) = remaining(tmp_path)
    assert sentence.startswith(f"`profile.yml`: `config: {left}` is retired")


def test_two_files_with_one_name_each_do_not_clash(tmp_path: Path) -> None:
    write_file(tmp_path, "profile.yml", NEW_PROFILE)
    write_file(tmp_path, "tiers/logbook.yml", OLD_PROFILE)

    apply_step(plan, tmp_path)

    assert (tmp_path / "tiers" / "logbook.yml").read_text(encoding="utf-8") == NEW_PROFILE


def test_a_login_file_that_is_a_link_is_left_and_named(tmp_path: Path) -> None:
    write_file(tmp_path, "profile.yml", "name: demo\n")
    write_file(tmp_path, "logins.yml", OLD_PROFILE)
    (tmp_path / "tiers").mkdir()
    (tmp_path / "tiers" / "logbook.yml").symlink_to("../logins.yml")

    assert plan(tmp_path) == {}
    (sentence,) = remaining(tmp_path)
    assert sentence.startswith("`tiers/logbook.yml`:")


@pytest.mark.parametrize("base", ["shared/base.yml", "../outside.yml"])
def test_a_base_in_another_repository_is_left_and_named(tmp_path: Path, base: str) -> None:
    root = tmp_path / "repo"
    write_file(root, "profile.yml", f"extends: {base}\n{OLD_PROFILE}")
    write_file(root, base, OLD_PROFILE)
    write_file(root, "shared/.git", "gitdir: ../.git/modules/shared\n")

    apply_step(plan, root)

    assert (root / base).read_text(encoding="utf-8") == OLD_PROFILE
    (sentence,) = remaining(root)
    assert sentence.startswith(f"`{base}`:")


def test_an_anchored_block_the_config_merges_in_is_named(tmp_path: Path) -> None:
    write_file(
        tmp_path,
        "profile.yml",
        "x-site: &site\n  pv_directory: {type: channelfinder}\nconfig:\n  <<: *site\n",
    )
    assert plan(tmp_path) == {}
    assert len(remaining(tmp_path)) == 1


@pytest.mark.parametrize("text", ["config: [\n", "", "- a\n", "config: pv_directory\n", "\xff"])
def test_a_file_without_a_config_mapping_has_no_work(tmp_path: Path, text: str) -> None:
    (tmp_path / "profile.yml").write_bytes(text.encode("latin-1"))
    assert plan(tmp_path) == {}
    assert remaining(tmp_path) == []


def test_a_tree_without_a_profile_has_no_work(tmp_path: Path) -> None:
    assert plan(tmp_path) == {}
    assert remaining(tmp_path) == []


def test_a_new_name_a_merge_brings_in_is_not_overridden(tmp_path: Path) -> None:
    merged = "<<: {channel_directory: {type: a}}"
    write_file(tmp_path, "profile.yml", f"config:\n  {merged}\n  pv_directory: {{type: b}}\n")
    assert plan(tmp_path) == {}
    [sentence] = remaining(tmp_path)
    assert sentence.startswith("`profile.yml`: `config: pv_directory` is retired")
