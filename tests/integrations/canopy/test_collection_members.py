"""The screen members of the facility collections, held to the library and the declared screen sets.

A facility collection (``web/canopy/collections/<id>.json``) names screens as
``library/<id>``. The checks that hold such a name to the screens the viewer
can open (the home screen, the entries of ``navigation.json``) hold a member
to them too: one below a declared set's folder is held to the set's directory
where this machine has it and left unjudged, with a note, where it does not;
every other member is held to the committed library. None of this needs
CANOPY installed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from osprey.integrations.canopy import FACILITY_COLLECTIONS_SUBPATH, LIBRARY_SUBPATH, library, stage
from osprey.integrations.canopy.library import ScreenSet
from osprey.integrations.canopy.push import deployment as push_deployment

SCREENS = ("overview", "magnets/all")
ABSENT = (
    "the screen set 'control-room' is at 'var/canopy/control-room', "
    "which is not a directory on this machine"
)

#: A collection like the facility's Phoebus one: two members of a declared set,
#: one committed screen, one tool.
PHOEBUS = {
    "name": "Phoebus",
    "members": [
        {"screen": "library/control-room/common/OpsLauncher"},
        {"screen": "library/control-room/common/ALSMain"},
        {"screen": "library/overview"},
        {"tool": "trace", "name": "Orbit"},
    ],
}


def _write_screens(directory: Path, *screens: str) -> None:
    for screen in screens:
        path = directory / f"{screen}.screen.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'{"kind": "screen"}\n')


def _report(root: Path) -> None:
    judged = library.judge(library.scan(root))
    report = {
        "generator": {"schema": "canopy-library-report/1", "canopy_version": "0.0.0"},
        "files": {
            "digest": judged.digest,
            "list": [{"path": path, "sha256": sha} for path, sha in judged.files],
        },
    }
    (root / library.REPORT_JSON).write_text(json.dumps(report) + "\n", "utf-8")
    (root / library.REPORT_MD).write_bytes(b"# report\n")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A deployment repo: a two-screen library, report current, and one collection."""
    repo = tmp_path / "deployment"
    root = repo / LIBRARY_SUBPATH
    _write_screens(root / "screens", *SCREENS)
    _report(root)
    for path in (root, *root.rglob("*")):
        path.chmod(0o755 if path.is_dir() else 0o644)
    _collection(repo, "phoebus", PHOEBUS)
    return repo


def _collection(repo: Path, name: str, document: object) -> None:
    directory = repo / FACILITY_COLLECTIONS_SUBPATH
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.json").write_text(json.dumps(document), "utf-8")


def _set(repo: Path, *screens: str) -> ScreenSet:
    directory = repo / "var" / "canopy" / "control-room"
    _write_screens(directory, *screens)
    return ScreenSet("control-room", "var/canopy/control-room", directory)


def _absent(repo: Path) -> ScreenSet:
    return ScreenSet("control-room", "var/canopy/control-room", repo / "var/canopy/control-room")


def _refusals(repo: Path, *screen_sets: ScreenSet) -> tuple[list[str], list[str]]:
    return library.collection_refusals(repo / FACILITY_COLLECTIONS_SUBPATH, SCREENS, screen_sets)


# --- the members ----------------------------------------------------------------------


def test_members_of_an_absent_set_are_left_unjudged_with_a_note(repo: Path) -> None:
    faults, notes = _refusals(repo, _absent(repo))
    assert faults == []
    assert notes == [f"collection: phoebus.json: 2 members are not judged here: {ABSENT}"]


def test_members_a_present_set_holds_pass(repo: Path) -> None:
    present = _set(repo, "common/OpsLauncher", "common/ALSMain")
    assert _refusals(repo, present) == ([], [])


def test_a_member_a_present_set_lacks_is_a_fault(repo: Path) -> None:
    present = _set(repo, "common/OpsLauncher")
    faults, notes = _refusals(repo, present)
    assert faults == [
        "collection: phoebus.json: members[1].screen: the screen set 'control-room' "
        "(var/canopy/control-room) holds no screen 'library/control-room/common/ALSMain'"
    ]
    assert notes == []


def test_a_member_neither_the_library_nor_a_set_holds_is_a_fault(repo: Path) -> None:
    _collection(repo, "elsewhere", {"name": "E", "members": [{"screen": "library/sr/gone"}]})
    faults, _notes = _refusals(repo, _absent(repo))
    assert faults == [
        "collection: elsewhere.json: members[0].screen: the library holds no screen "
        "'library/sr/gone'"
    ]


def test_without_the_declaration_a_set_member_is_held_to_the_library(repo: Path) -> None:
    faults, notes = _refusals(repo)
    assert [fault.split(": ")[2] for fault in faults] == ["members[0].screen", "members[1].screen"]
    assert notes == []


@pytest.mark.parametrize(
    "content",
    ["{not json", json.dumps(["a list"]), json.dumps({"members": "none"})],
)
def test_a_file_canopy_refuses_is_left_to_canopy(repo: Path, content: str) -> None:
    """The format is CANOPY's check; here only the screens a member names are judged."""
    (repo / FACILITY_COLLECTIONS_SUBPATH / "broken.json").write_text(content, "utf-8")
    assert _refusals(repo, _set(repo, "common/OpsLauncher", "common/ALSMain")) == ([], [])


def test_no_collections_directory_judges_nothing(tmp_path: Path) -> None:
    assert library.collection_refusals(tmp_path / "none", SCREENS, ()) == ([], [])


# --- the build step and the push review -----------------------------------------------


def test_freshness_holds_the_collections_to_the_library_and_the_sets(repo: Path) -> None:
    root = repo / LIBRARY_SUBPATH
    collections = repo / FACILITY_COLLECTIONS_SUBPATH
    verdict = library.library_is_fresh(root, [_absent(repo)], collections)
    assert verdict
    assert verdict.notes == (f"collection: phoebus.json: 2 members are not judged here: {ABSENT}",)

    refused = library.library_is_fresh(root, [_set(repo, "common/OpsLauncher")], collections)
    assert not refused
    assert refused.lines[0].startswith("collection: phoebus.json: members[1].screen: ")
    assert refused.lines[1] == (f"correct the collection in {collections}, or remove the member")


def test_the_build_step_judges_the_collections(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        stage.SCREEN_SETS_ENV, stage.screen_sets_env({"control-room": "var/canopy/control-room"})
    )
    notes = stage.check_library(repo)
    assert notes == (f"collection: phoebus.json: 2 members are not judged here: {ABSENT}",)

    _set(repo, "common/OpsLauncher")
    with pytest.raises(stage.StaleLibrary) as refused:
        stage.check_library(repo)
    assert "holds no screen 'library/control-room/common/ALSMain'" in str(refused.value)


def test_the_push_review_judges_the_collections(repo: Path) -> None:
    declared = {"control-room": "var/canopy/control-room"}
    config = {"web": {"panels": {"canopy": {"screen_sets": declared}}}}
    deployment = push_deployment.Deployment(repo, config, repo / LIBRARY_SUBPATH, "docker")
    push_deployment._check_fresh(deployment)

    _set(repo, "common/OpsLauncher")
    with pytest.raises(push_deployment.Refusal) as refused:
        push_deployment._check_fresh(deployment)
    assert "holds no screen 'library/control-room/common/ALSMain'" in str(refused.value.lines)
