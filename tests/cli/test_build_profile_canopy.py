"""`osprey build` and `osprey validate` judge `web.panels.canopy.home_screen` against the library.

A home screen below the folder of a declared screen set
(`web.panels.canopy.screen_sets`) is held to the set's directory, and is a
warning, not a refusal, on a machine that does not hold that directory.

A build that names no CANOPY payload leaves the panel out of the render.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner, Result

from osprey.cli.build_cmd import build
from osprey.cli.build_profile_canopy import (
    HOME_SCREEN_KEY,
    SCREEN_SETS_KEY,
    canopy_home_screen_errors,
    canopy_screen_set_warnings,
    without_unstaged_panel,
)
from osprey.cli.validate_cmd import validate
from osprey.deployment.web_terminals.artifacts import resolve_render_inputs
from osprey.deployment.web_terminals.render import render_web_terminals
from osprey.integrations.canopy.library import find_home_screen
from tests._builds import init_project
from tests.fixtures.lifecycle_repo import EXEMPLAR_DIRNAME, build_exemplar_repo

PANELS = ["canopy"]

# --------------------------------------------------------------------------- #
# Unit half
# --------------------------------------------------------------------------- #


def _screen(library: Path, screen_id: str, kind: str = "screen") -> Path:
    path = library / "screens" / f"{screen_id}.screen.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"kind": kind, "widgets": []}))
    return path


@pytest.fixture
def library(tmp_path: Path) -> Path:
    root = tmp_path / "data" / "canopy" / "library"
    _screen(root, "facility/overview")
    _screen(root, "sr/orbit-feedback")
    return root


def _errors(value, library: Path, panels=PANELS) -> list[str]:
    return canopy_home_screen_errors({HOME_SCREEN_KEY: value}, panels, library)


def test_a_screen_the_library_holds_draws_no_error(library: Path):
    assert _errors("facility/overview", library) == []
    assert find_home_screen(library, "facility/overview").found


def test_the_helper_names_the_store_path_and_the_file(library: Path):
    home = find_home_screen(library, "sr/orbit-feedback")
    assert home.store_path == "screens/sr/orbit-feedback.screen.json"
    assert home.path == library / "screens" / "sr" / "orbit-feedback.screen.json"
    assert home.screens == ("facility/overview", "sr/orbit-feedback")


def test_a_missing_screen_names_key_id_path_fix_and_holdings(library: Path):
    (error,) = _errors("facility/nope", library)
    assert "`web.panels.canopy.home_screen`" in error
    assert "'facility/nope'" in error
    assert str(library / "screens" / "facility" / "nope.screen.json") in error
    assert "remove the key" in error
    assert "'facility/overview', 'sr/orbit-feedback'" in error


@pytest.mark.parametrize(
    ("spelling", "affix"),
    [
        pytest.param("library/facility/overview", "`library/` prefix", id="library-prefix"),
        pytest.param("facility/overview.screen.json", "`.screen.json` suffix", id="screen-suffix"),
    ],
)
def test_an_affix_gets_a_fix_naming_the_plain_id(library: Path, spelling: str, affix: str):
    (error,) = _errors(spelling, library)
    assert affix in error
    assert "Write it as 'facility/overview'." in error


def test_prefix_and_suffix_together_get_one_plain_id(library: Path):
    (error,) = _errors("library/facility/overview.screen.json", library)
    assert "prefix" in error and "suffix" in error
    assert "Write it as 'facility/overview'." in error


@pytest.mark.parametrize(
    "value",
    ["/facility/overview", "facility/../facility/overview", "../library/facility/overview"],
    ids=["leading-slash", "dotdot-inside", "dotdot-leading"],
)
def test_an_id_that_is_not_a_relative_path_is_refused(library: Path, value: str):
    (error,) = _errors(value, library)
    assert repr(value) in error
    assert "relative path under screens/" in error


def test_a_dotfile_screen_is_refused_as_the_listing_refuses_it(library: Path):
    _screen(library, ".hidden/overview")
    (error,) = _errors(".hidden/overview", library)
    assert "listing refuses it" in error
    assert "dotfile" in error


def test_a_symlinked_screen_is_refused_as_the_listing_refuses_it(library: Path):
    link = library / "screens" / "facility" / "linked.screen.json"
    link.symlink_to(library / "screens" / "facility" / "overview.screen.json")
    (error,) = _errors("facility/linked", library)
    assert "listing refuses it" in error
    assert "symlink" in error
    assert not find_home_screen(library, "facility/linked").found


def test_no_library_is_refused(tmp_path: Path):
    (error,) = _errors("facility/overview", tmp_path / "data" / "canopy" / "library")
    assert "no screen library" in error
    assert "The library holds no screens." in error


def test_a_file_whose_kind_is_not_screen_is_refused(library: Path):
    _screen(library, "facility/members", kind="collection")
    (error,) = _errors("facility/members", library)
    assert "not a screen" in error
    assert "'collection'" in error


def test_a_file_that_is_not_json_is_refused(library: Path):
    (library / "screens" / "facility" / "broken.screen.json").write_text("{not json")
    (error,) = _errors("facility/broken", library)
    assert "not a screen" in error


def test_the_holdings_list_stops_at_ten(library: Path):
    for index in range(10):
        _screen(library, f"extra/screen-{index:02d}")
    (error,) = _errors("facility/nope", library)
    # In list order the ten extras come first; the library's own two are counted.
    assert "'extra/screen-09'" in error
    assert "'sr/orbit-feedback'" not in error
    assert "and 2 more" in error


def test_canopy_not_selected_leaves_the_key_inert(library: Path):
    assert _errors("facility/nope", library, panels=["ariel"]) == []
    assert _errors("facility/nope", library, panels=None) == []


@pytest.mark.parametrize("value", ["", None], ids=["empty", "null"])
def test_an_unset_value_means_the_first_screen(library: Path, value):
    assert _errors(value, library) == []


def test_an_environment_reference_is_not_judged(library: Path):
    assert _errors("${HOME_SCREEN}", library) == []


def test_a_non_string_value_is_refused(library: Path):
    (error,) = _errors(5, library)
    assert "not a screen id" in error


def test_a_nested_spelling_is_named_as_written(library: Path):
    config = {"web": {"panels": {"canopy": {"home_screen": "facility/nope"}}}}
    (error,) = canopy_home_screen_errors(config, PANELS, library)
    assert "`web: panels: canopy: home_screen`" in error


# --------------------------------------------------------------------------- #
# No payload named: the panel leaves the render
# --------------------------------------------------------------------------- #


@dataclasses.dataclass
class _Profile:
    """The three fields the payload rule reads, on a dataclass as the real profile is."""

    web_panels: list[str]
    default_panel: str | None
    skills: list[str]


def _canopy_profile() -> _Profile:
    profile = _Profile(
        web_panels=["artifacts", "canopy"],
        default_panel="canopy",
        skills=["canopy-operator", "canopy-screens", "canopy-panel-builder", "logbook"],
    )
    profile.inherited_preset = "demo"  # type: ignore[attr-defined]
    return profile


@pytest.fixture
def no_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OSPREY_CANOPY_PAYLOAD", raising=False)
    monkeypatch.delenv("OSPREY_CANOPY_PAYLOAD_CHECK", raising=False)


@pytest.mark.usefixtures("no_payload")
def test_naming_no_payload_takes_the_panel_its_default_and_its_skills_out(tmp_path: Path):
    profile = _canopy_profile()

    kept = without_unstaged_panel(profile, tmp_path)

    assert kept.web_panels == ["artifacts"]
    assert kept.default_panel is None
    assert kept.skills == ["logbook"]
    assert kept.inherited_preset == "demo"
    assert profile.web_panels == ["artifacts", "canopy"], "the input is not edited"


def test_a_named_payload_keeps_the_panel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OSPREY_CANOPY_PAYLOAD", str(tmp_path / "payload"))
    profile = _canopy_profile()

    assert without_unstaged_panel(profile, tmp_path) is profile


@pytest.mark.usefixtures("no_payload")
def test_a_payload_named_in_the_repo_env_keeps_the_panel(tmp_path: Path):
    (tmp_path / ".env").write_text(f"OSPREY_CANOPY_PAYLOAD={tmp_path / 'payload'}\n")
    profile = _canopy_profile()

    assert without_unstaged_panel(profile, tmp_path) is profile


@pytest.mark.usefixtures("no_payload")
def test_skipped_staging_keeps_the_panel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OSPREY_CANOPY_PAYLOAD_CHECK", "0")
    profile = _canopy_profile()

    assert without_unstaged_panel(profile, tmp_path) is profile


def test_a_build_running_no_lifecycle_step_takes_the_panel_out_though_a_payload_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("OSPREY_CANOPY_PAYLOAD_CHECK", raising=False)
    monkeypatch.setenv("OSPREY_CANOPY_PAYLOAD", str(tmp_path / "payload"))
    kept = without_unstaged_panel(_canopy_profile(), tmp_path, staging_runs=False)
    assert kept.web_panels == ["artifacts"]


@pytest.mark.usefixtures("no_payload")
def test_skipped_staging_keeps_the_panel_with_no_lifecycle_step_either(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("OSPREY_CANOPY_PAYLOAD_CHECK", "0")
    profile = _canopy_profile()
    assert without_unstaged_panel(profile, tmp_path, staging_runs=False) is profile


@pytest.mark.usefixtures("no_payload")
def test_a_profile_without_the_panel_is_returned_as_is(tmp_path: Path):
    profile = _Profile(web_panels=["artifacts"], default_panel="artifacts", skills=["logbook"])

    assert without_unstaged_panel(profile, tmp_path) is profile


# --------------------------------------------------------------------------- #
# Unit half — declared screen sets
# --------------------------------------------------------------------------- #

SET_HOME = "generated/home/home-facility"


@pytest.fixture
def set_repo(tmp_path: Path) -> Path:
    """A repo whose committed library holds one screen and whose set directory is absent."""
    _screen(tmp_path / "web" / "canopy" / "library", "facility/overview")
    return tmp_path


def _set_config(home=SET_HOME, sets=None) -> dict:
    declared = {"generated": "var/canopy/generated"} if sets is None else sets
    return {HOME_SCREEN_KEY: home, SCREEN_SETS_KEY: declared}


def _set_errors(repo: Path, config: dict, panels=PANELS) -> list[str]:
    return canopy_home_screen_errors(config, panels, repo / "web" / "canopy" / "library", repo)


def _write_set_screen(repo: Path, screen_id: str) -> None:
    path = repo / "var" / "canopy" / "generated" / f"{screen_id}.screen.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"kind": "screen", "widgets": []}))


def test_a_home_screen_of_a_set_this_machine_lacks_is_a_warning_not_an_error(set_repo: Path):
    assert _set_errors(set_repo, _set_config()) == []
    (warning,) = canopy_screen_set_warnings(_set_config(), PANELS, set_repo)
    assert (
        f"`{SCREEN_SETS_KEY}`: the screen set 'generated' is at 'var/canopy/generated'" in warning
    )
    assert "not a directory on this machine" in warning
    assert f"`{HOME_SCREEN_KEY}` ({SET_HOME!r}) is not judged here" in warning


def test_a_set_this_machine_holds_is_judged_and_draws_no_warning(set_repo: Path):
    _write_set_screen(set_repo, "home/other")
    (error,) = _set_errors(set_repo, _set_config())
    assert f"`{HOME_SCREEN_KEY}` to {SET_HOME!r}" in error
    assert "the screen set 'generated' holds no such screen" in error
    assert "var/canopy/generated/home/home-facility.screen.json" in error
    assert "The library holds" not in error
    _write_set_screen(set_repo, "home/home-facility")
    assert _set_errors(set_repo, _set_config()) == []
    assert canopy_screen_set_warnings(_set_config(), PANELS, set_repo) == []


def test_an_absent_set_warns_without_a_home_screen_in_it(set_repo: Path):
    (warning,) = canopy_screen_set_warnings(_set_config(home="facility/overview"), PANELS, set_repo)
    assert "is not judged here" not in warning
    assert "`osprey up` creates a missing directory empty" in warning


def test_an_id_outside_the_set_is_still_held_to_the_library(set_repo: Path):
    (error,) = _set_errors(set_repo, _set_config(home="facility/missing"))
    assert "the library holds no such screen" in error


def test_without_the_declaration_the_set_screen_is_refused(set_repo: Path):
    (error,) = _set_errors(set_repo, {HOME_SCREEN_KEY: SET_HOME})
    assert "the library holds no such screen" in error


def test_a_malformed_declaration_is_refused_by_its_key(set_repo: Path):
    errors = _set_errors(set_repo, _set_config(home=None, sets={"a/b": "var/x"}))
    assert errors == [
        f"The profile's config: block sets `{SCREEN_SETS_KEY}`, but 'a/b' is not one folder "
        "name: a set is served directly below screens/."
    ]


def test_a_set_named_like_a_committed_folder_is_refused(set_repo: Path):
    (error,) = _set_errors(set_repo, _set_config(home=None, sets={"facility": "var/facility"}))
    assert "the committed library holds that folder (screen_set: screens/facility:" in error


def test_the_declaration_is_inert_without_the_panel(set_repo: Path):
    config = _set_config(sets={"a/b": "var/x"})
    assert _set_errors(set_repo, config, panels=["artifacts"]) == []
    assert canopy_screen_set_warnings(_set_config(), ["artifacts"], set_repo) == []


# --------------------------------------------------------------------------- #
# CLI half: a small deployment showing the panel, and the exemplar
# --------------------------------------------------------------------------- #

#: Opens the ``config:`` block of the profile and of each tier it is inserted in.
ANCHOR = "\nconfig:\n"

#: A line of the exemplar below its own ``home_screen``, which a line after it overrides.
EXEMPLAR_ANCHOR = "  web.panels.canopy.vole_bytes_max: 268435456\n"

#: The tiers of the small deployment: two that inherit the profile's lists, and
#: one that states its own.
TIERS = {
    "readonly": "name: Read only\nconfig:\n  control_system.writes: never\n",
    "readwrite": "name: Read write\nconfig:\n  control_system.writes: asked\n",
    "own": "name: Own\nlists: own\nweb_panels: [canopy]\nskills: [canopy-operator]\n",
}


@pytest.fixture(scope="module")
def materialized(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A hello-world repo that shows the panel in every render, to edit copies of."""
    root = init_project(tmp_path_factory.mktemp("home-screen"), "hello-world", "small")
    profile = root / "profile.yml"
    body = profile.read_text()
    assert body.count("\nweb_panels: []") == 1 and body.count("\nskills:") == 1
    profile.write_text(
        body.replace("\nweb_panels: []", "\nweb_panels: [canopy]").replace(
            "\nskills:", "\ndefault_panel: canopy\nskills:\n  - canopy-operator\n#"
        )
    )
    # A block of its own, so every render says whether it shows the panel.
    _insert(profile, ANCHOR, "  web.panels.canopy.vole_bytes_max: 268435456")
    _screen(root / "web" / "canopy" / "library", "facility/overview")
    (root / "tiers").mkdir(exist_ok=True)
    for name, text in TIERS.items():
        (root / "tiers" / f"{name}.yml").write_text(text)
    return root


@pytest.fixture
def repo(materialized: Path, tmp_path: Path) -> Path:
    target = tmp_path / materialized.name
    shutil.copytree(materialized, target, symlinks=True)
    return target


def _insert(path: Path, anchor: str, line: str) -> None:
    body = path.read_text()
    assert body.count(anchor) == 1
    path.write_text(body.replace(anchor, anchor + line + "\n"))


def _set_home(repo: Path, value: str, anchor: str = ANCHOR) -> None:
    _insert(repo / "profile.yml", anchor, f"  web.panels.canopy.home_screen: {value}")


def _set_tier_home(repo: Path, tier: str, value: str) -> None:
    _insert(
        repo / "tiers" / f"{tier}.yml",
        ANCHOR,
        f"  web.panels.canopy.home_screen: {value}",
    )


def _build(repo: Path):
    return CliRunner().invoke(build, ["--repo", str(repo), "--skip-deps", "--skip-lifecycle"])


def _validate(*args: str):
    return CliRunner().invoke(validate, [*args])


def test_validate_passes_a_home_screen_the_library_holds(repo: Path):
    _set_home(repo, "facility/overview")
    result = _validate("--repo", str(repo))
    assert result.exit_code == 0, result.output
    assert "Profile is valid" in result.output


def test_validate_refuses_a_tier_overriding_to_a_missing_id(repo: Path):
    _set_tier_home(repo, "readonly", "ro/missing")
    result = _validate("--repo", str(repo))
    assert result.exit_code == 2, result.output
    assert "tiers/readonly.yml:" in result.output
    assert "'ro/missing'" in result.output


def test_validate_of_the_tier_itself_refuses_it(repo: Path):
    _set_tier_home(repo, "readonly", "ro/missing")
    result = _validate(str(repo / "tiers" / "readonly.yml"))
    assert result.exit_code == 2, result.output
    assert "'ro/missing'" in result.output
    assert "ro/missing.screen.json" in result.output


def _declare_set(repo: Path) -> None:
    _insert(
        repo / "profile.yml",
        ANCHOR,
        "  web.panels.canopy.screen_sets:\n    generated: var/canopy/generated",
    )


def test_validate_warns_about_a_home_screen_of_a_set_this_machine_lacks(repo: Path):
    _declare_set(repo)
    _set_home(repo, SET_HOME)
    result = _validate("--repo", str(repo))
    assert result.exit_code == 0, result.output
    flat = " ".join(result.output.split())
    assert "the screen set 'generated' is at 'var/canopy/generated'" in flat
    assert flat.count("is not judged here") == 1  # the tiers inherit it; said once
    assert "Profile is valid" in result.output


def test_validate_holds_the_home_screen_to_a_set_this_machine_has(repo: Path):
    _declare_set(repo)
    _set_home(repo, SET_HOME)
    _write_set_screen(repo, "home/other")
    result = _validate("--repo", str(repo))
    assert result.exit_code == 2, result.output
    assert "the screen set 'generated' holds no such screen" in " ".join(result.output.split())
    _write_set_screen(repo, "home/home-facility")
    result = _validate("--repo", str(repo))
    assert result.exit_code == 0, result.output
    assert "is not judged here" not in result.output


def test_build_refuses_a_home_screen_a_present_set_lacks(repo: Path):
    _declare_set(repo)
    _set_home(repo, SET_HOME)
    _write_set_screen(repo, "home/other")
    result = _build(repo)
    assert result.exit_code == 2, result.output
    assert "the screen set 'generated' holds no such screen" in " ".join(result.output.split())
    assert not (repo / "build" / "config.yml").exists()


def test_build_refuses_a_tier_overriding_to_a_missing_id(repo: Path):
    _set_tier_home(repo, "readwrite", "rw/missing")
    result = _build(repo)
    assert result.exit_code == 2, result.output
    assert "tiers/readwrite.yml:" in result.output
    assert "'rw/missing'" in result.output
    assert not (repo / "build" / "config.yml").exists()


def _rendered_configs(repo: Path) -> list[Path]:
    return [
        repo / "build" / "config.yml",
        *sorted((repo / "build").glob(f"{repo.name}-*/config.yml")),
    ]


def _canopy_enabled(config: Path) -> bool:
    panels = yaml.safe_load(config.read_text())["web"]["panels"]
    return bool(panels.get("canopy", {}).get("enabled"))


def _rendered_canopy_skills(repo: Path) -> list[Path]:
    """The panel's own skills in any render; an application's skill is not one of them."""
    from osprey.cli.build_profile_canopy import CANOPY_SKILLS

    return [
        path
        for name in CANOPY_SKILLS
        for path in (repo / "build").glob(f"**/.claude/skills/{name}")
    ]


def test_a_build_naming_no_payload_leaves_the_panel_out_and_says_so_once(
    repo: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("OSPREY_CANOPY_PAYLOAD_CHECK", raising=False)
    monkeypatch.delenv("OSPREY_CANOPY_PAYLOAD", raising=False)
    result = _build(repo)
    assert result.exit_code == 0, result.output
    assert result.output.count("CANOPY panel off") == 1
    configs = _rendered_configs(repo)
    assert len(configs) == 1 + len(TIERS)
    assert [c for c in configs if _canopy_enabled(c)] == []
    assert _rendered_canopy_skills(repo) == []


def test_a_skip_lifecycle_build_leaves_the_panel_out_though_a_payload_is_named(
    repo: Path, monkeypatch: pytest.MonkeyPatch
):
    """``--skip-lifecycle`` runs no ``pre_build``, so nothing is staged for the panel."""
    monkeypatch.delenv("OSPREY_CANOPY_PAYLOAD_CHECK", raising=False)
    monkeypatch.setenv("OSPREY_CANOPY_PAYLOAD", str(repo.parent / "payload"))
    result = _build(repo)
    assert result.exit_code == 0, result.output
    assert result.output.count("CANOPY panel off: --skip-lifecycle") == 1
    configs = _rendered_configs(repo)
    assert len(configs) == 1 + len(TIERS)
    assert [c for c in configs if _canopy_enabled(c)] == []
    assert _rendered_canopy_skills(repo) == []


@pytest.fixture(scope="module")
def built_with_set(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Result]:
    """The exemplar with a declared set, built with staging switched off; read only."""
    repo = build_exemplar_repo(tmp_path_factory.mktemp("declared-set") / EXEMPLAR_DIRNAME)
    _declare_set(repo)
    _set_home(repo, SET_HOME, EXEMPLAR_ANCHOR)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("OSPREY_CANOPY_PAYLOAD_CHECK", "0")
        result = _build(repo)
    assert result.exit_code == 0, result.output
    return repo, result


def test_a_skip_lifecycle_build_with_staging_switched_off_keeps_the_panel(
    built_with_set: tuple[Path, Result],
):
    repo, result = built_with_set
    assert "CANOPY panel off" not in result.output
    assert _canopy_enabled(repo / "build" / "config.yml")
    assert (repo / "build" / ".claude" / "skills" / "canopy-operator").is_dir()


def test_a_build_binds_a_declared_set_into_every_terminal_showing_the_panel(
    built_with_set: tuple[Path, Result],
):
    repo, result = built_with_set
    assert "is not judged here" in " ".join(result.output.split())
    # The web stack's compose is rendered by the start verb, from the build's
    # config and the renders it wrote.
    config = yaml.safe_load((repo / "build" / "config.yml").read_text())
    inputs = resolve_render_inputs(config, repo)
    compose = yaml.safe_load(render_web_terminals(config, **inputs)["docker-compose.web.yml"])
    binds = {
        name: [
            volume
            for volume in service.get("volumes") or []
            if isinstance(volume, str) and volume.startswith("./var/canopy/generated:")
        ]
        for name, service in compose["services"].items()
    }
    # The three tiers show the panel; the single-purpose cards do not.
    assert binds["web-alice"] == [
        f"./var/canopy/generated:/app/{EXEMPLAR_DIRNAME}-readwrite/web/canopy/library/screens/generated:ro"
    ]
    assert binds["web-bob"] and binds["web-carol"]
    assert binds["web-logbook"] == []
    assert binds["nginx"] == []
