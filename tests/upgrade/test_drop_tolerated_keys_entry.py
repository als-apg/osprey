"""The entry deleting the profile keys nothing reads.

The entry's own examples cover the plain cases. These cover every spelling, the
comments that go or stay, the comment a release shipped about a refused key,
the ``lattice`` application whose panel carries a retired panel's name, and the
previous release's login files.
"""

from __future__ import annotations

import shutil
import tarfile
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_facility.ledger import apply_plan, check_plan, load_entry_function

REPO_ROOT = Path(__file__).resolve().parents[2]
LOGIN_DIR = "personas"  # retired-spelling
PREVIOUS_LOGINS = REPO_ROOT / "tests" / "fixtures" / "previous_release_repo" / LOGIN_DIR
SNAPSHOTS = sorted((Path(__file__).parent / "fixtures" / "from_2026_11").glob("*.tar.gz"))

#: What ``osprey init`` of 2026.11 wrote under ``control_system.writes``.
SHIPPED = (
    "  # Extra tools the kill switch refuses while writes are off. Framework write\n"
    "  # tools are covered automatically; list your own servers' write tools here.\n"
    "  # control_system.write_tools: [mcp__my_server__dangerous_write]\n"
)

plan = load_entry_function(DEPLOYMENT_ENTRIES / "021-drop-tolerated-keys" / "step.py", "plan")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def _after(root: Path, text: str) -> str:
    """What the step makes of *text* as the profile."""
    _write(root / "profile.yml", text)
    apply_plan(check_plan(plan(root), root))
    assert plan(root) == {}
    return (root / "profile.yml").read_bytes().decode("utf-8")


@pytest.mark.parametrize("flow", [False, True, None], ids=["block", "flow", "mixed"])
@pytest.mark.parametrize(
    ("config", "left"),
    [
        (
            {"web": {"app_name": "Mine", "bar_items": {"header": ["clock"]}}},
            {"web": {"app_name": "Mine"}},
        ),
        (
            {"web.bar_items": ["clock"], "web.bar_items.locked": True, "web.app_name": "Mine"},
            {"web.app_name": "Mine"},
        ),
        ({"web": {"bar_items": {}}, "cli": {"theme": "x"}}, {"cli": {"theme": "x"}}),
        ({"web.ui_mode": "simple"}, {}),
        ({"web": {"ui_mode": "expert", "theme": "main"}}, {"web": {"theme": "main"}}),
        (
            {"artifact_server": {"example_artifact": False, "host": "127.0.0.1"}},
            {"artifact_server": {"host": "127.0.0.1"}},
        ),
        ({"artifact_server": {"example_artifact": True}}, {}),
        ({"lattice_dashboard.port": 9400, "web.theme": "main"}, {"web.theme": "main"}),
        ({"lattice_dashboard": {"host": "127.0.0.1"}}, {}),
        (
            {"web": {"panels": {"lattice": {"label": "OPTICS"}, "okf": True}}},
            {"web": {"panels": {"okf": True}}},
        ),
        ({"web.panels.lattice.enabled": True}, {}),
        ({"web.panels": {"lattice": True}, "web": {"panels.lattice.label": "X"}}, {}),
    ],
)
def test_every_spelling_goes_with_the_mapping_it_empties(
    tmp_path: Path, config: dict[str, Any], left: dict[str, Any], flow: bool | None
) -> None:
    text = yaml.safe_dump({"config": config, "name": "x"}, default_flow_style=flow)
    assert yaml.safe_load(_after(tmp_path, text)) == {"config": left, "name": "x"}


@pytest.mark.parametrize(
    "text",
    [
        "config:\n  web.terminal: false\n  web.panels.ariel.label: LOG\n",
        "config:\n  web: {}\n  artifact_server.page_size: 50\n",
        "web_panels: [ariel]\ndefault_panel: ariel\n",
        "exclude:\n  web_panels: [lattice]\n",
        "web:\n  ui_mode: expert\n",
        "config: [\n",
        "",
        "- a\n",
    ],
)
def test_a_profile_without_the_keys_has_no_work(tmp_path: Path, text: str) -> None:
    _write(tmp_path / "profile.yml", text)
    assert plan(tmp_path) == {}


def test_the_panel_leaves_the_selection(tmp_path: Path) -> None:
    text = "web_panels:\n- ariel\n- 'lattice'  # optics\n# notes\n- okf\n"
    assert _after(tmp_path, text) == "web_panels:\n- ariel\n# notes\n- okf\n"
    assert _after(tmp_path, "web_panels: [lattice, ariel]\n") == "web_panels: [ariel]\n"
    assert _after(tmp_path, "web_panels:\n  - lattice\nname: x\n") == "web_panels: []\nname: x\n"


def test_a_file_holding_only_the_default_panel_stays_a_mapping(tmp_path: Path) -> None:
    assert _after(tmp_path, "default_panel: lattice\n") == "{}\n"


@pytest.mark.parametrize("where", ["profile.yml", "base.yml", "profiles/host.yml"])
def test_the_default_panel_stays_when_a_layer_names_the_application(
    tmp_path: Path, where: str
) -> None:
    _write(tmp_path / "profile.yml", "extends: base.yml\n")
    _write(tmp_path / "base.yml", "name: base\n")
    _write(tmp_path / "tiers" / "optics.yml", "default_panel: lattice\n")
    assert list(plan(tmp_path)) == ["tiers/optics.yml"]

    _write(tmp_path / where, "extends: base.yml\napps:\n  lattice:\n")
    assert plan(tmp_path) == {}


def test_the_comment_goes_with_its_key(tmp_path: Path) -> None:
    text = (
        "config:\n"
        "  # The name in the title bar.\n"
        "  web.app_name: Mine\n"
        "  # The layout,\n"
        "  # for every login.\n"
        "  web.ui_mode: expert\n"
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
    text = "config:\n  # The web terminal.\n  web.ui_mode: expert\n  web.theme: main\n"
    assert _after(tmp_path, text) == "config:\n  # The web terminal.\n  web.theme: main\n"


def test_a_section_heading_is_kept(tmp_path: Path) -> None:
    text = "config:\n  # ── Web ──────\n  # The layout.\n  web.ui_mode: expert\n\n  a: 1\n"
    assert _after(tmp_path, text) == "config:\n  # ── Web ──────\n\n  a: 1\n"


def test_a_block_text_and_line_endings_survive(tmp_path: Path) -> None:
    text = (
        "config:\r\n  a: |\r\n    one\r\n\r\n  web.bar_items: |\r\n    x\r\n    y\r\n\r\n"
        "  b:   2 # two\r\n"
    )
    assert _after(tmp_path, text) == "config:\r\n  a: |\r\n    one\r\n\r\n  b:   2 # two\r\n"


def test_a_key_whose_anchor_is_used_elsewhere_is_named(tmp_path: Path) -> None:
    text = "config:\n  web.bar_items: &items [clock]\n  other: *items\n"
    _write(tmp_path / "profile.yml", text)
    with pytest.raises(
        ValueError, match="`profile.yml` holds `web.bar_items` in a block an anchor"
    ):
        plan(tmp_path)


def test_an_alias_value_goes_and_its_anchor_stays(tmp_path: Path) -> None:
    text = "config:\n  other: &items [clock]\n  web.bar_items: *items\n"
    assert _after(tmp_path, text) == "config:\n  other: &items [clock]\n"


def test_a_link_and_a_file_of_another_repository_that_hold_a_key_are_named(tmp_path: Path) -> None:
    _write(tmp_path / "shared.yml", "config:\n  web.ui_mode: expert\n")
    _write(tmp_path / "site" / "base.yml", "config:\n  web.ui_mode: expert\n")
    _write(tmp_path / "site" / ".git", "gitdir: ../.git/modules/site\n")
    _write(tmp_path / "profile.yml", "extends: site/base.yml\n")
    (tmp_path / "tiers").mkdir()
    (tmp_path / "tiers" / "readonly.yml").symlink_to("../shared.yml")
    with pytest.raises(ValueError) as refused:
        plan(tmp_path)
    for file in ("site/base.yml", "tiers/readonly.yml"):
        assert f"`{file}` holds `web.ui_mode` and is a link or a file of another" in str(
            refused.value
        )


@pytest.mark.parametrize("apps", ["apps: 5\n", "apps: [lattice]\n", "apps: {lattice: {}}\nx: [\n"])
def test_a_login_whose_apps_cannot_be_read_keeps_the_default_panel_of_every_file(
    tmp_path: Path, apps: str
) -> None:
    _write(tmp_path / "profile.yml", "default_panel: lattice\n")
    _write(tmp_path / "tiers" / "optics.yml", apps)
    with pytest.raises(ValueError, match="`tiers/optics.yml` cannot be read and may name"):
        plan(tmp_path)


@pytest.mark.parametrize("snapshot", SNAPSHOTS, ids=lambda path: path.name)
def test_a_released_profile_loses_exactly_the_shipped_comment(
    tmp_path: Path, snapshot: Path
) -> None:
    with tarfile.open(snapshot) as archive:
        member = archive.extractfile("profile.yml")
        assert member is not None
        text = member.read().decode("utf-8")
    assert text.count(SHIPPED) == 1
    assert _after(tmp_path, text) == text.replace(SHIPPED, "")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("mcp__my_server__dangerous_write", "mcp__magnets__ramp"),
        ("  # control_system", "  control_system"),
        ("[mcp__my_server__dangerous_write]", "[mcp__my_server__dangerous_write]  # ours"),
        ("Extra tools", "Our extra tools"),
        ("here.\n", "here.\n  # Ask the controls group first.\n"),
    ],
)
def test_an_edited_shipped_comment_is_left(tmp_path: Path, old: str, new: str) -> None:
    edited = SHIPPED.replace(old, new)
    assert edited != SHIPPED
    _write(tmp_path / "profile.yml", f"config:\n  a: 1\n{edited}  b: 2\n")
    assert plan(tmp_path) == {}


def test_the_shipped_comment_goes_whatever_the_line_ends(tmp_path: Path) -> None:
    text = f"config:\n  a: 1\n{SHIPPED}  # Names.\n  b: 2\n".replace("\n", "\r\n")
    assert _after(tmp_path, text) == "config:\r\n  a: 1\r\n  # Names.\r\n  b: 2\r\n"
    assert _after(tmp_path, f"config:\n  a: 1\n{SHIPPED.rstrip()}") == "config:\n  a: 1\n"


def test_the_shipped_comment_goes_beside_a_key(tmp_path: Path) -> None:
    text = f"config:\n  # Mine.\n  web.ui_mode: expert\n{SHIPPED}  web.theme: main\n"
    assert _after(tmp_path, text) == "config:\n  web.theme: main\n"


def test_the_shipped_lines_inside_a_value_are_left(tmp_path: Path) -> None:
    _write(tmp_path / "profile.yml", f"notes: |\n  Before.\n{SHIPPED}")
    assert plan(tmp_path) == {}


def test_the_previous_releases_logins_lose_exactly_their_dead_keys(tmp_path: Path) -> None:
    shutil.copytree(PREVIOUS_LOGINS, tmp_path / "tiers")
    apply_plan(check_plan(plan(tmp_path), tmp_path))

    for path in sorted((tmp_path / "tiers").glob("*.yml")):
        before = yaml.safe_load((PREVIOUS_LOGINS / path.name).read_text(encoding="utf-8"))
        for key in ("web.ui_mode", "artifact_server.example_artifact"):
            before["config"].pop(key, None)
        text = path.read_text(encoding="utf-8")
        assert yaml.safe_load(text) == before, path.name
        assert "No shipped example plot" not in text
    assert plan(tmp_path) == {}
