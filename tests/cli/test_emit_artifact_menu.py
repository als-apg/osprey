"""An emitted profile is menu-complete: every selectable artifact is either
active in one of the six lists or offered as a commented entry."""

import pytest

from osprey.agent_runner.build_artifacts import BuildArtifactCatalog
from osprey.cli.build_profile_emit import (
    _MENU_HEADER,
    artifact_menu_catalog,
    emit_standalone_profile_yaml,
)
from osprey.cli.build_profile_merge import _apply_exclude
from osprey_connectors.errors import BuildProfileError
from tests.cli.test_emit_partition import emit_under_hash_seed


def _emit(preset: str) -> str:
    return emit_standalone_profile_yaml(preset, (), "Emitted", project_name="emitted")


def test_catalog_covers_the_five_profile_list_keys() -> None:
    menu = artifact_menu_catalog()
    assert set(menu) == {"hooks", "skills", "agents", "output_styles", "web_panels"}
    # Panels that are universal (always served) are not offered as opt-ins.
    panel_names = [name for name, _ in menu["web_panels"]]
    assert "artifacts" not in panel_names
    assert "okf" in panel_names


def test_menu_offers_unselected_panels() -> None:
    # hello-world selects no panel; every built-in panel is offered.
    text = _emit("hello-world")
    for panel in ("channel-finder", "jupyter", "okf", "system-health"):
        assert f"# - {panel}" in text


def test_menu_dedupes_against_preset_comment_mentions() -> None:
    # The preset's skills list already discusses setup-mode in a hand-written
    # comment; the generated menu must not offer it a second time.
    text = _emit("demo")
    assert text.count("setup-mode") == 1


def test_every_selectable_artifact_is_active_or_offered() -> None:
    text = _emit("demo")
    for entries in artifact_menu_catalog().values():
        for name, _description in entries:
            assert name in text, f"{name} is neither active nor offered"


def test_empty_lists_still_offer_the_menu() -> None:
    # hello-world selects few skills; the menu lands beneath its list.
    text = _emit("hello-world")
    assert _MENU_HEADER in text
    assert "# - session-report" in text


def test_the_skills_menu_offers_no_skill_a_pointer_ships() -> None:
    # `diagnose` and `artifacts` ship with the always-on pointers that name
    # them, so neither is an opt-in.
    text = _emit("hello-world")
    for skill in ("diagnose", "artifacts"):
        assert f"# - {skill} " not in text, skill


def test_menu_insertion_is_deterministic(tmp_path) -> None:
    """The same bytes from interpreters that iterate sets in different orders."""
    first = emit_under_hash_seed(["demo"], 0, tmp_path / "seed-0.json")
    second = emit_under_hash_seed(["demo"], 1, tmp_path / "seed-1.json")
    assert first["demo"] == second["demo"]


def test_the_hooks_menu_offers_no_helper() -> None:
    helpers = {name.removeprefix("hooks/") for name in BuildArtifactCatalog.default().helpers()}
    offered = {name for name, _ in artifact_menu_catalog()["hooks"]}
    assert helpers
    assert not offered & helpers


def test_a_bare_helper_under_exclude_hooks_is_refused() -> None:
    with pytest.raises(BuildProfileError, match="Remove it from hooks:"):
        _apply_exclude({"hooks": ["approval"]}, {"hooks": ["safety-file"]})
