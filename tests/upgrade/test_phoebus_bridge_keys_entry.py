"""The entry deleting the keys of the removed Phoebus bridge.

The entry's own examples cover the plain cases. These cover every spelling, the
neighbours that stay, the comments that go or stay, the keys an anchor or a
merge holds in place, and the files the step reads.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_facility.ledger import load_entry_function, load_ledger, verify_examples
from tests.upgrade.entry_steps import apply_step, git_repository, write_file, write_files

ENTRY = DEPLOYMENT_ENTRIES / "039-phoebus-bridge-keys"
BRIDGE_TOOLS = (
    "phoebus_list_displays",
    "phoebus_perceive",
    "phoebus_perceive_region",
    "phoebus_snapshot",
    "phoebus_open_panel",
    "phoebus_open_databrowser",
    "phoebus_panel_lookup",
    "phoebus_drive",
)

plan = load_entry_function(ENTRY / "step.py", "plan")


def _after(root: Path, text: str) -> str:
    """What the step makes of *text* as the profile."""
    path = write_file(root, "profile.yml", text)
    apply_step(plan, root)
    return path.read_bytes().decode("utf-8")


def test_the_entry_examples_hold() -> None:
    entries, problems = load_ledger(DEPLOYMENT_ENTRIES, "deployment")
    assert problems == []
    (entry,) = [entry for entry in entries if entry.path == ENTRY]
    assert verify_examples(entry) == []


# --- which keys --------------------------------------------------------------


@pytest.mark.parametrize("flow", [False, True, None], ids=["block", "flow", "mixed"])
@pytest.mark.parametrize(
    ("config", "left"),
    [
        ({"phoebus.host": "127.0.0.1", "web.terminal": True}, {"web.terminal": True}),
        ({"phoebus": {"port": 7979, "panels": ["a.bob"]}, "cli": {"a": 1}}, {"cli": {"a": 1}}),
        ({"phoebus": {}}, {}),
        ({"phoebus": None, "phoebus.archiver_url": None}, {}),
        ({"claude_code.servers.phoebus.enabled": True}, {}),
        ({"claude_code": {"servers": {"phoebus": {"enabled": True}}}}, {}),
        (
            {"claude_code": {"provider": "x", "servers.phoebus": {"enabled": True}}},
            {"claude_code": {"provider": "x"}},
        ),
        (
            {"claude_code.servers": {"phoebus2": {"extends": "phoebus", "env": {"A": "b"}}}},
            {},
        ),
        (
            {
                "claude_code.servers.screens.extends": "phoebus",
                "claude_code.servers.screens.env": {"A": "b"},
                "claude_code": {"servers": {"screens": {"enabled": False}, "x": {"url": "u"}}},
            },
            {"claude_code": {"servers": {"x": {"url": "u"}}}},
        ),
        ({"approval.tools.phoebus_drive": "always"}, {}),
        (
            {"approval": {"enabled": True, "tools": {"phoebus_snapshot": "skip"}}},
            {"approval": {"enabled": True}},
        ),
        (
            {"approval.tools": {**dict.fromkeys(BRIDGE_TOOLS, "always"), "entry_create": "skip"}},
            {"approval.tools": {"entry_create": "skip"}},
        ),
    ],
)
def test_every_spelling_goes_with_the_block_it_empties(
    tmp_path: Path, config: dict[str, Any], left: dict[str, Any], flow: bool | None
) -> None:
    text = yaml.safe_dump({"config": config, "name": "x"}, default_flow_style=flow)
    assert yaml.safe_load(_after(tmp_path, text)) == {"config": left, "name": "x"}


@pytest.mark.parametrize(
    "text",
    [
        "config:\n  claude_code.servers:\n    bluesky2: {extends: bluesky}\n",
        "config:\n  approval.tools.entry_create: always\n",
        "config:\n  web.panels.screens: {url: 'http://display:6080'}\n",
        "config:\n  channel_directory.alarm_log.type: phoebus_alarm_logger\n",
        "config:\n  approval: {tools: {}}\n  claude_code.servers: {}\n",
        "phoebus:\n  host: 127.0.0.1\n",
        "config: phoebus\n",
        "config: [\n",
        "",
        "- a\n",
    ],
)
def test_a_profile_without_the_keys_has_no_work(tmp_path: Path, text: str) -> None:
    write_file(tmp_path, "profile.yml", text)
    assert plan(tmp_path) == {}


def test_a_login_that_sets_up_a_second_bridge_loses_those_keys(tmp_path: Path) -> None:
    write_files(
        tmp_path,
        {
            "profile.yml": "config:\n  claude_code.servers.screens: {extends: phoebus}\n",
            "tiers/ops.yml": "name: Ops\nconfig:\n  claude_code.servers.screens.enabled: false\n",
        },
    )
    assert apply_step(plan, tmp_path) == ["profile.yml", "tiers/ops.yml"]
    assert (tmp_path / "tiers/ops.yml").read_text(encoding="utf-8") == "name: Ops\nconfig: {}\n"


def test_a_server_another_file_declares_otherwise_stays_there(tmp_path: Path) -> None:
    lane = "config:\n  claude_code.servers.screens: {extends: bluesky}\n"
    switch = "config:\n  claude_code.servers.screens.enabled: false\n"
    write_files(
        tmp_path,
        {
            "profile.yml": "config:\n  claude_code.servers.screens: {extends: phoebus}\n",
            "tiers/a.yml": lane,
            "tiers/b.yml": switch,
        },
    )
    assert apply_step(plan, tmp_path) == ["profile.yml"]


# --- the text ----------------------------------------------------------------


def test_the_comment_goes_with_its_key(tmp_path: Path) -> None:
    text = (
        "config:\n"
        "  # The name in the title bar.\n"
        "  web.app_name: Mine\n"
        "  # The bridge,\n"
        "  # on the console.\n"
        "  phoebus.host: 127.0.0.1\n"
        "  phoebus.port: 7979\n"
        "  # The theme.\n"
        "  web.theme: main\n"
    )
    assert _after(tmp_path, text) == (
        "config:\n"
        "  # The name in the title bar.\n"
        "  web.app_name: Mine\n"
        "  # The theme.\n"
        "  web.theme: main\n"
    )


def test_a_comment_over_a_key_that_stays_is_kept(tmp_path: Path) -> None:
    text = "config:\n  # The console.\n  phoebus.port: 7979\n  web.theme: main\n"
    assert _after(tmp_path, text) == "config:\n  # The console.\n  web.theme: main\n"


def test_an_emptied_config_keeps_its_other_comments(tmp_path: Path) -> None:
    text = "config:  # ours\n  # ── Screens ──\n\n  # The bridge.\n  phoebus.port: 1\nname: x\n"
    assert _after(tmp_path, text) == "config: {}  # ours\n  # ── Screens ──\n\nname: x\n"


def test_a_block_text_and_line_endings_survive(tmp_path: Path) -> None:
    text = (
        "config:\r\n  a: |\r\n    one\r\n\r\n  phoebus:\r\n    panels:\r\n    - x\r\n  b:   2 # two"
    )
    assert _after(tmp_path, text) == "config:\r\n  a: |\r\n    one\r\n\r\n  b:   2 # two"


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("{phoebus.port: 1, a: 2}", "{a: 2}"),
        ("{a: 2, phoebus.port: 1}", "{a: 2}"),
        ("{a: 2, phoebus.port: 1,}", "{a: 2,}"),
        ("{ phoebus.port: 1 }", "{}"),
        ("{a: 2,  # two\n  phoebus.port: 1}", "{a: 2  # two\n  }"),
        ("{\n  a: 2,  # two\n  # one\n  phoebus.port: 1\n  }", "{\n  a: 2  # two\n  }"),
        ("{\n  # one\n  phoebus.port: 1,  # x\n\n  a: 2,\n  }", "{\n\n  a: 2,\n  }"),
    ],
)
def test_a_flow_mapping_loses_the_key_and_one_comma(
    tmp_path: Path, before: str, after: str
) -> None:
    assert _after(tmp_path, f"config: {before}\n") == f"config: {after}\n"


# --- anchors and merges ------------------------------------------------------


def test_a_key_whose_anchor_another_block_uses_is_named(tmp_path: Path) -> None:
    text = (
        "config:\n"
        "  phoebus.panels: &screens [a.bob]\n"
        "  approval.tools.phoebus_drive: always\n"
        "  web.panels.x: *screens\n"
    )
    with pytest.raises(
        ValueError, match="`profile.yml` holds `phoebus.panels` in a block an anchor"
    ):
        _after(tmp_path, text)


def test_keys_of_the_bridge_that_share_an_anchor_all_go(tmp_path: Path) -> None:
    text = (
        "config:\n"
        "  phoebus.snapshot_dir: &where shots\n"
        "  phoebus:\n"
        "    panels:\n"
        "    - a.bob\n"
        "    - *where\n"
        "  web.theme: main\n"
    )
    assert _after(tmp_path, text) == "config:\n  web.theme: main\n"


def test_a_key_that_uses_an_anchor_goes_and_the_anchor_stays(tmp_path: Path) -> None:
    text = "config:\n  web.host: &host 10.0.0.7\n  phoebus.host: *host\n"
    assert _after(tmp_path, text) == "config:\n  web.host: &host 10.0.0.7\n"


@pytest.mark.parametrize(
    "text",
    [
        "x-site: &site\n  phoebus.port: 1\nconfig:\n  <<: *site\n  web.theme: main\n",
        "x-site: &site\n  phoebus.port: 1\nconfig: *site\n",
        "config:\n  claude_code.servers: &all\n    phoebus: {enabled: true}\n  other: *all\n",
    ],
    ids=["merge", "whole-config", "shared-parent"],
)
def test_a_key_in_a_shared_block_is_named(tmp_path: Path, text: str) -> None:
    write_file(tmp_path, "profile.yml", text)
    with pytest.raises(ValueError, match="`profile.yml` holds `.*phoebus.*` in a block an anchor"):
        plan(tmp_path)


def test_a_second_bridge_that_merges_its_settings_goes(tmp_path: Path) -> None:
    text = (
        "x-second: &second {extends: phoebus}\n"
        "config:\n"
        "  claude_code.servers.screens:\n"
        "    <<: *second\n"
        "    enabled: true\n"
        "  web.theme: main\n"
    )
    assert _after(tmp_path, text) == (
        "x-second: &second {extends: phoebus}\nconfig:\n  web.theme: main\n"
    )


# --- the files ---------------------------------------------------------------


def test_every_base_login_and_variant_is_read(tmp_path: Path) -> None:
    key = "config:\n  phoebus.port: 7979\n"
    write_files(
        tmp_path,
        {
            "profile.yml": "extends: bases/a.yml\n",
            "bases/a.yml": f"extends: b.yml\n{key}",
            "bases/b.yml": key,
            "tiers/ops.yaml": key,
            "profiles/night.yml": f"extends: bases/night.yml\n{key}",
            "bases/night.yml": key,
            "notes/unread.yml": key,
            "tiers/broken.yml": "config: [\n",
        },
    )
    assert apply_step(plan, tmp_path) == [
        "bases/a.yml",
        "bases/b.yml",
        "bases/night.yml",
        "profiles/night.yml",
        "tiers/ops.yaml",
    ]


def test_a_link_and_a_file_of_another_repository_that_hold_a_key_are_named(tmp_path: Path) -> None:
    key = "config:\n  phoebus.port: 7979\n"
    root = tmp_path / "repo"
    write_files(
        root,
        {
            "profile.yml": "extends: site/base.yml\n",
            "site/base.yml": f"extends: ../../outside.yml\n{key}",
            "shared.yml": key,
        },
    )
    write_file(tmp_path, "outside.yml", key)
    git_repository(root / "site")
    (root / "tiers").mkdir()
    (root / "tiers" / "readonly.yml").symlink_to("../shared.yml")
    with pytest.raises(ValueError) as refused:
        plan(root)
    for file in ("site/base.yml", "tiers/readonly.yml"):
        assert f"`{file}` holds `phoebus.port` and is a link or a file" in str(refused.value)
    assert "outside.yml" not in str(refused.value)


def test_the_note_names_what_a_person_deletes_and_searches_for() -> None:
    note = yaml.safe_load((ENTRY / "entry.yml").read_text(encoding="utf-8"))["note"]
    for name in (
        "PHOEBUS_BRIDGE_URL",
        "PHOEBUS_REQUIRE_HANDLE",
        "PHOEBUS_ARCHIVER_URL",
        "`.env`",
        "mcp__phoebus__",
        *(f"`{tool}`" for tool in BRIDGE_TOOLS),
    ):
        assert name in note
