"""The entry deleting the profile keys nothing reads.

The entry's own examples cover the plain cases. These cover every spelling, the
comments that go or stay, the ``lattice`` application whose panel carries a
retired panel's name, and the previous release's login files.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_facility.ledger import apply_plan, check_plan, load_entry_function

REPO_ROOT = Path(__file__).resolve().parents[2]
LOGIN_DIR = "personas"  # retired-spelling
PREVIOUS_LOGINS = REPO_ROOT / "tests" / "fixtures" / "previous_release_repo" / LOGIN_DIR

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


def test_a_key_whose_anchor_is_used_elsewhere_is_left(tmp_path: Path) -> None:
    text = "config:\n  web.bar_items: &items [clock]\n  other: *items\n"
    _write(tmp_path / "profile.yml", text)
    assert plan(tmp_path) == {}


def test_an_alias_value_goes_and_its_anchor_stays(tmp_path: Path) -> None:
    text = "config:\n  other: &items [clock]\n  web.bar_items: *items\n"
    assert _after(tmp_path, text) == "config:\n  other: &items [clock]\n"


def test_a_file_of_another_repository_is_left(tmp_path: Path) -> None:
    _write(tmp_path / "shared.yml", "config:\n  web.ui_mode: expert\n")
    _write(tmp_path / "site" / "base.yml", "config:\n  web.ui_mode: expert\n")
    _write(tmp_path / "site" / ".git", "gitdir: ../.git/modules/site\n")
    _write(tmp_path / "profile.yml", "extends: site/base.yml\n")
    (tmp_path / "tiers").mkdir()
    (tmp_path / "tiers" / "readonly.yml").symlink_to("../shared.yml")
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
