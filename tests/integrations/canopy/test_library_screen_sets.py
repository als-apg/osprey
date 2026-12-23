"""Screen sets: screens the host serves from a directory of its own, as a folder of the library.

A deployment declares each set under ``web.panels.canopy.screen_sets``. The
checks that hold a screen id to the library (the home screen, the entries of
``navigation.json``) hold an id below a set's folder to the set's directory,
and leave it unjudged, saying so, on a machine that does not have that
directory. None of this needs CANOPY installed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from osprey.integrations.canopy import LIBRARY_SUBPATH, library, stage
from osprey.integrations.canopy.library import ScreenSet, declared_screen_sets
from osprey.integrations.canopy.push import deployment as push_deployment

SCREENS = ("overview", "magnets/all", "magnets/sector-1", "magnets/spare")

NAVIGATION = [
    {"screen": "library/overview"},
    {
        "label": "Generated",
        "children": [
            {"screen": "library/generated/home/home-facility"},
            {"screen": "library/generated/sr/magnets"},
        ],
    },
]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A committed library of four screens under ``overview`` and ``magnets/``, report current."""
    root = tmp_path / "library"
    _write_set(root / "screens", *SCREENS)
    _report(root)
    for path in (root, *root.rglob("*")):
        path.chmod(0o755 if path.is_dir() else 0o644)
    return root


def _report(root: Path) -> None:
    judged = library.judge(library.scan(root))
    report = {
        "generator": {"schema": "canopy-library-report/1", "canopy_version": "0.0.0"},
        "files": {
            "digest": judged.digest,
            "list": [{"path": path, "sha256": sha} for path, sha in judged.files],
        },
    }
    (root / library.REPORT_JSON).write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    (root / library.REPORT_MD).write_bytes(b"# report\n")


def _navigation(root: Path, content: object) -> None:
    path = root / library.NAVIGATION_NAME
    path.write_text(json.dumps(content), "utf-8")
    path.chmod(0o644)


def _write_set(directory: Path, *screens: str) -> Path:
    for screen in screens:
        path = directory / f"{screen}.screen.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'{"kind": "screen"}\n')
    return directory


@pytest.fixture
def present(tmp_path: Path) -> ScreenSet:
    """A set this machine holds, with the two screens :data:`NAVIGATION` names."""
    directory = _write_set(tmp_path / "var" / "generated", "home/home-facility", "sr/magnets")
    return ScreenSet("generated", "var/generated", directory)


@pytest.fixture
def absent(tmp_path: Path) -> ScreenSet:
    """A set declared for a directory this machine does not hold."""
    return ScreenSet("generated", "var/generated", tmp_path / "var" / "generated")


# --- the declaration ------------------------------------------------------------------


def test_no_declaration_declares_no_set(tmp_path: Path) -> None:
    assert declared_screen_sets(None, tmp_path) == ((), ())


def test_a_relative_directory_is_read_against_the_repo(tmp_path: Path) -> None:
    sets, faults = declared_screen_sets({"generated": "var/canopy/generated"}, tmp_path)
    assert faults == ()
    assert sets == (
        ScreenSet("generated", "var/canopy/generated", tmp_path / "var/canopy/generated"),
    )
    assert not sets[0].present
    (tmp_path / "var/canopy/generated").mkdir(parents=True)
    assert sets[0].present


def test_an_absolute_directory_is_kept(tmp_path: Path) -> None:
    sets, _faults = declared_screen_sets({"generated": str(tmp_path / "elsewhere")}, "/repo")
    assert sets[0].path == tmp_path / "elsewhere"


def test_an_environment_reference_names_no_path_here(tmp_path: Path) -> None:
    sets, faults = declared_screen_sets({"generated": "${SCREENS_DIR}/generated"}, tmp_path)
    assert faults == ()
    assert sets[0].path is None
    assert not sets[0].present
    assert "names no path until the environment is read" in sets[0].absence


@pytest.mark.parametrize(
    ("declared", "fault"),
    [
        (["generated"], "expected a mapping of folder name to host directory"),
        ({"a/b": "var/x"}, "'a/b' is not one folder name"),
        ({"..": "var/x"}, "'..' is not one folder name"),
        ({".hidden": "var/x"}, "'.hidden' is not a folder the library can hold (a dotfile"),
        ({"var": "var/x"}, "'var' is not a folder the library can hold (a name the image build"),
        ({"": "var/x"}, "'' is not a folder name"),
        ({3: "var/x"}, "3 is not a folder name"),
        ({"generated": ""}, "'generated' names no host directory"),
        ({"generated": None}, "'generated' names no host directory"),
        ({"Generated": "var/x", "generated": "var/y"}, "differ only in case"),
    ],
)
def test_a_declaration_the_library_cannot_serve_is_a_fault(
    tmp_path: Path, declared: object, fault: str
) -> None:
    _sets, faults = declared_screen_sets(declared, tmp_path)
    assert len(faults) == 1
    assert fault in faults[0]


def test_a_well_formed_set_survives_a_fault_beside_it(tmp_path: Path) -> None:
    sets, faults = declared_screen_sets({"a/b": "var/x", "generated": "var/y"}, tmp_path)
    assert [screen_set.name for screen_set in sets] == ["generated"]
    assert len(faults) == 1


def test_a_directory_inside_the_committed_library_is_refused(tmp_path: Path) -> None:
    committed = tmp_path / LIBRARY_SUBPATH
    inside = (LIBRARY_SUBPATH / "screens" / "generated").as_posix()
    sets, faults = declared_screen_sets({"generated": inside}, tmp_path, committed)
    assert sets == ()
    assert "inside the committed library" in faults[0]


# --- the home screen ------------------------------------------------------------------


def test_a_screen_a_present_set_holds_is_found(root: Path, present: ScreenSet) -> None:
    home = library.find_home_screen(root, "generated/home/home-facility", [present])
    assert home.found
    assert home.screen_set is present
    assert home.store_path == "screens/generated/home/home-facility.screen.json"
    assert home.path == present.path / "home" / "home-facility.screen.json"


def test_a_screen_a_present_set_lacks_is_refused(root: Path, present: ScreenSet) -> None:
    home = library.find_home_screen(root, "generated/home/missing", [present])
    assert not home.found
    assert home.problem == "the screen set 'generated' holds no such screen"
    assert home.looked_in == present.path / "home" / "missing.screen.json"
    assert home.unjudged is None


def test_a_screen_of_an_absent_set_is_neither_found_nor_refused(
    root: Path, absent: ScreenSet
) -> None:
    home = library.find_home_screen(root, "generated/home/home-facility", [absent])
    assert not home.found
    assert home.problem is None
    assert home.unjudged == (
        "the screen set 'generated' is at 'var/generated', which is not a directory on this machine"
    )


def test_an_id_outside_every_set_is_held_to_the_library(root: Path, absent: ScreenSet) -> None:
    assert library.find_home_screen(root, "overview", [absent]).found
    missing = library.find_home_screen(root, "elsewhere/x", [absent])
    assert missing.problem == "the library holds no such screen"
    # The folder alone names no screen of the set.
    assert library.find_home_screen(root, "generated", [absent]).problem is not None


def test_without_the_declaration_a_set_screen_is_refused_as_before(root: Path) -> None:
    home = library.find_home_screen(root, "generated/home/home-facility")
    assert home.problem == "the library holds no such screen"


def test_a_set_file_that_is_no_screen_is_refused(root: Path, present: ScreenSet) -> None:
    assert present.path is not None
    (present.path / "home" / "collection.screen.json").write_text(json.dumps({"kind": "other"}))
    home = library.find_home_screen(root, "generated/home/collection", [present])
    assert home.problem == "that file is not a screen (its `kind` is 'other')"


def test_a_set_screen_is_refused_as_the_listing_would_refuse_it(
    root: Path, present: ScreenSet
) -> None:
    assert present.path is not None
    _write_set(present.path, ".hidden/x")
    (present.path / "home" / "link.screen.json").symlink_to(
        present.path / "home" / "home-facility.screen.json"
    )
    hidden = library.find_home_screen(root, "generated/.hidden/x", [present])
    assert hidden.problem is not None
    assert "dotfile: screens/generated/.hidden" in hidden.problem
    linked = library.find_home_screen(root, "generated/home/link", [present])
    assert linked.problem is not None
    assert "symlink: screens/generated/home/link.screen.json" in linked.problem
    # A directory of the screen's name is no screen.
    (present.path / "home" / "dir.screen.json").mkdir()
    assert library.find_home_screen(root, "generated/home/dir", [present]).problem == (
        "the screen set 'generated' holds no such screen"
    )


# --- the navigation -------------------------------------------------------------------


def test_a_navigation_into_a_present_set_is_fresh(root: Path, present: ScreenSet) -> None:
    _navigation(root, NAVIGATION)
    verdict = library.library_is_fresh(root, [present])
    assert verdict
    assert verdict.notes == ()


def test_a_navigation_into_an_absent_set_is_fresh_with_a_note(
    root: Path, absent: ScreenSet
) -> None:
    _navigation(root, NAVIGATION)
    verdict = library.library_is_fresh(root, [absent])
    assert verdict
    assert verdict.lines == ("report is current (4 files)",)
    assert verdict.notes == (
        "navigation: navigation.json: 2 entries are not judged here: the screen set "
        "'generated' is at 'var/generated', which is not a directory on this machine",
    )


def test_a_screen_a_present_set_lacks_is_a_navigation_fault(root: Path, present: ScreenSet) -> None:
    assert present.path is not None
    (present.path / "sr" / "magnets.screen.json").unlink()
    _navigation(root, NAVIGATION)
    lines = library.library_is_fresh(root, [present]).lines
    assert lines[0] == (
        "navigation: navigation.json: navigation[1].children[1].screen: the screen set "
        "'generated' (var/generated) holds no screen 'library/generated/sr/magnets'"
    )


def test_a_committed_screen_is_still_held_to_the_library(root: Path, absent: ScreenSet) -> None:
    _navigation(root, [*NAVIGATION, {"screen": "library/gone"}])
    lines = library.library_is_fresh(root, [absent]).lines
    assert "navigation[2].screen: the library holds no screen 'library/gone'" in lines[0]


def test_without_the_declaration_the_navigation_is_refused_as_before(root: Path) -> None:
    _navigation(root, NAVIGATION)
    verdict = library.library_is_fresh(root)
    assert not verdict
    assert len([line for line in verdict.lines if line.startswith("navigation:")]) == 2


def test_the_set_is_in_no_list_and_no_digest(root: Path, present: ScreenSet) -> None:
    assert library.library_is_fresh(root, [present]).lines == ("report is current (4 files)",)


def test_a_committed_folder_of_a_sets_name_is_refused(root: Path) -> None:
    magnets = ScreenSet("Magnets", "var/magnets", None)
    verdict = library.library_is_fresh(root, [magnets])
    assert not verdict
    assert verdict.lines == (
        "screen_set: screens/magnets: the screen set 'Magnets' is served over that folder; "
        "move or rename it, or rename the set",
    )
    assert library.screen_set_refusals(root.parent / "no-library", [magnets]) == []


# --- the build step -------------------------------------------------------------------


@pytest.fixture
def deployment(tmp_path: Path, root: Path) -> Path:
    """A deployment repo whose library names two screens of the ``generated`` set."""
    _navigation(root, NAVIGATION)
    repo = tmp_path / "deployment"
    (repo / LIBRARY_SUBPATH).parent.mkdir(parents=True)
    root.rename(repo / LIBRARY_SUBPATH)
    return repo


def test_the_build_step_refuses_the_navigation_without_the_declaration(
    deployment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(stage.SCREEN_SETS_ENV, raising=False)
    with pytest.raises(stage.StaleLibrary):
        stage.check_library(deployment)


def test_the_build_step_notes_a_set_this_machine_lacks(
    deployment: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(
        stage.SCREEN_SETS_ENV, stage.screen_sets_env({"generated": "var/canopy/generated"})
    )
    monkeypatch.delenv(stage.PAYLOAD_ENV, raising=False)
    notes = stage.check_library(deployment)
    assert len(notes) == 1 and "2 entries are not judged here" in notes[0]
    stage.run(deployment, None)
    assert "canopy library: navigation: navigation.json: 2 entries" in capsys.readouterr().out


def test_the_build_step_holds_the_navigation_to_a_set_it_has(
    deployment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(
        stage.SCREEN_SETS_ENV, stage.screen_sets_env({"generated": "var/canopy/generated"})
    )
    _write_set(deployment / "var" / "canopy" / "generated", "home/home-facility")
    with pytest.raises(stage.StaleLibrary) as refused:
        stage.check_library(deployment)
    assert "holds no screen 'library/generated/sr/magnets'" in str(refused.value)
    _write_set(deployment / "var" / "canopy" / "generated", "sr/magnets")
    assert stage.check_library(deployment) == ()


@pytest.mark.parametrize("declared", [None, {}, [], "generated"])
def test_no_declaration_exports_nothing(declared: object) -> None:
    assert stage.screen_sets_env(declared) == ""


def test_a_value_that_is_not_json_declares_no_set(
    deployment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(stage.SCREEN_SETS_ENV, "{not json")
    with pytest.raises(stage.StaleLibrary):
        stage.check_library(deployment)


# --- the push review ------------------------------------------------------------------


def _push_deployment(repo: Path, declared: object) -> push_deployment.Deployment:
    config = {"web": {"panels": {"canopy": {"screen_sets": declared}}}}
    return push_deployment.Deployment(repo, config, repo / LIBRARY_SUBPATH, "docker")


def test_a_push_review_reads_the_sets_from_the_rendered_config(deployment: Path) -> None:
    with pytest.raises(push_deployment.Refusal) as refused:
        push_deployment._check_fresh(_push_deployment(deployment, None))
    assert "the library holds no screen 'library/generated/home/home-facility'" in str(
        refused.value.lines
    )

    push_deployment._check_fresh(_push_deployment(deployment, {"generated": "var/generated"}))

    _write_set(deployment / "var" / "generated", "home/home-facility")
    with pytest.raises(push_deployment.Refusal) as refused:
        push_deployment._check_fresh(_push_deployment(deployment, {"generated": "var/generated"}))
    assert "holds no screen 'library/generated/sr/magnets'" in str(refused.value.lines)
